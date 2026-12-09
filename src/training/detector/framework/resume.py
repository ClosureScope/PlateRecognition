"""Validated epoch-boundary recovery into a fresh run; no parent writes."""

import json
import os
from copy import deepcopy
from pathlib import Path

import torch

from plate_recognition.detection.yolo11 import ULTRALYTICS_VERSION
from plate_recognition.paths import read_json
from plate_recognition.training.plate_detector.data import sha256, write_json


def validate_resume(args):
    checkpoint = Path(args.resume).resolve()
    expected = getattr(args, "resume_sha256", None)
    if not checkpoint.is_file() or not expected or sha256(checkpoint) != expected:
        raise ValueError("Resume requires an existing checkpoint and matching --resume-sha256")
    parent = checkpoint.parent.parent.parent
    if checkpoint.parent != parent / "framework/weights":
        raise ValueError("Resume checkpoint must belong to a recorded framework/weights directory")
    if args.output.resolve().is_relative_to(parent):
        raise ValueError("Resume output must be outside the parent run")
    config = read_json(parent / "config.json")
    environment = json.loads((parent / "environment.json").read_text())
    if (
        environment["torch"] != str(torch.__version__)
        or environment["ultralytics_pin"] != ULTRALYTICS_VERSION
    ):
        raise ValueError("Resume requires the original torch and Ultralytics versions")
    for key in ("epochs", "batch_size", "imgsz", "lr", "seed", "train_limit", "val_limit"):
        if config[key] != getattr(args, key):
            raise ValueError(
                f"Resume must preserve parent {key}; epochs is the original total budget"
            )
    # Only explicitly hash-pinned, locally generated training checkpoints are unpickled.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    epoch = state.get("epoch", -1)
    if not isinstance(epoch, int) or epoch < 0 or epoch + 1 >= args.epochs:
        raise ValueError("Resume requires an unfinished epoch checkpoint, not stripped best/last")
    if not state.get("optimizer") or state.get("ema") is None or state.get("updates") is None:
        raise ValueError("Resume checkpoint must retain optimizer and EMA state")
    if state.get("version") != ULTRALYTICS_VERSION:
        raise ValueError("Resume checkpoint version mismatch")
    for relative, digest in environment.get("lock_hashes", {}).items():
        from plate_recognition.paths import PROJECT as PROJECT_ROOT

        lock = (PROJECT_ROOT / relative).resolve()
        if not lock.is_relative_to(PROJECT_ROOT) or sha256(lock) != digest:
            raise ValueError("Resume requires unchanged recorded dependency locks")
    if state.get("recovery_schema") != "yolo11-epoch-recovery-1" or not state.get(
        "raw_model_state"
    ):
        raise ValueError(
            "Use full-precision recovery.pt; legacy compressed checkpoints are not supported"
        )
    recorded = state["train_args"]
    for key, value in {
        "epochs": args.epochs,
        "batch": args.batch_size,
        "imgsz": args.imgsz,
        "lr0": args.lr,
        "seed": args.seed,
        "optimizer": "AdamW",
        "amp": False,
        "fliplr": 0.0,
        "flipud": 0.0,
    }.items():
        if recorded.get(key) != value:
            raise ValueError(f"Resume checkpoint configuration mismatch: {key}")
    rows = [json.loads(line) for line in (parent / "metrics.jsonl").read_text().splitlines()]
    boundary = [r for r in rows if r["event"] == "epoch" and r["epoch"] == epoch + 1]
    if len(boundary) != 1:
        raise ValueError("Resume requires exactly one recorded checkpoint epoch boundary")
    return {
        "parent": parent,
        "checkpoint": checkpoint,
        "sha256": expected,
        "completed_epochs": epoch + 1,
        "initial_global_step": boundary[0]["global_step"],
        "elapsed_offset": boundary[0]["elapsed_seconds"],
        "parent_recorded_step": max(r["global_step"] for r in rows),
        "data": json.loads((parent / "data/provenance.json").read_text()),
    }


def verify_data(plan, dataset):
    current = json.loads((Path(dataset).parent / "provenance.json").read_text())
    if current.get("sampling") != plan["data"].get("sampling"):
        raise ValueError("Resume sampling changed")
    for key in (
        "selection_sha256",
        "canonical_manifest_sha256",
        "supervised_manifest_sha256",
        "records",
    ):
        if current[key] != plan["data"][key]:
            raise ValueError(f"Resume data changed: {key}")


def restored_state_equal(actual, expected):
    """Compare restored optimizer/scaler values after framework dtype/device casts."""
    if isinstance(expected, torch.Tensor):
        return isinstance(actual, torch.Tensor) and torch.equal(
            actual.detach().cpu().double(), expected.detach().cpu().double()
        )
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(restored_state_equal(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(restored_state_equal(a, b) for a, b in zip(actual, expected, strict=True))
        )
    return actual == expected


def cpu_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_snapshot(v) for v in value)
    return deepcopy(value)


def isolated_trainer(output):
    from ultralytics.models.yolo.pose import PoseTrainer

    destination = Path(output).resolve() / "framework"

    class IsolatedPoseTrainer(PoseTrainer):
        def check_resume(self, overrides):
            super().check_resume(overrides)
            if self.resume:
                # Upstream restores the parent's args, including its save_dir and data.
                # Replace every writable destination before BaseTrainer creates files.
                self.args.save_dir = str(destination)
                self.args.project = str(destination.parent)
                self.args.name = destination.name
                self.args.exist_ok = False
                self.args.data = overrides["data"]
                self.args.workers = 0
                self.args.plots = False
                self.args.cache = False
                self.args.device = overrides["device"]

        def save_model(self):
            super().save_model()
            # The upstream inference/epoch files quantize EMA and optimizer to fp16.
            # Keep an atomic independent recovery checkpoint before final stripping.
            from ultralytics.utils.torch_utils import unwrap_model

            state = torch.load(self.last, map_location="cpu", weights_only=False)
            state.update(
                recovery_schema="yolo11-epoch-recovery-1",
                raw_model_state=cpu_snapshot(unwrap_model(self.model).state_dict()),
                ema=deepcopy(unwrap_model(self.ema.ema)).cpu().float(),
                optimizer=cpu_snapshot(self.optimizer.state_dict()),
                scaler=cpu_snapshot(self.scaler.state_dict()),
            )
            temporary = self.wdir / "recovery.pt.tmp"
            torch.save(state, temporary)
            os.replace(temporary, self.wdir / "recovery.pt")

        def setup_model(self):
            checkpoint = super().setup_model()
            if self.resume:
                self.model.load_state_dict(checkpoint["raw_model_state"], strict=True)
            return checkpoint

        def resume_training(self, ckpt):
            super().resume_training(ckpt)
            if self.resume:
                optimizer_equal = restored_state_equal(
                    self.optimizer.state_dict(), ckpt["optimizer"]
                )
                scaler_equal = restored_state_equal(
                    self.scaler.state_dict(), ckpt.get("scaler", {})
                )
                if not optimizer_equal or not scaler_equal or self.ema.updates != ckpt["updates"]:
                    raise ValueError("Optimizer/scaler/EMA recovery mismatch")
                # Select best only within this continuation. An ancestor's best model
                # may predate the selected checkpoint and is retained in the ancestor.
                self.best_fitness = float("-inf")
                write_json(
                    destination.parent / "resume-restoration.json",
                    {
                        "start_epoch": self.start_epoch + 1,
                        "optimizer_state_entries": len(self.optimizer.state),
                        "optimizer_values_verified": optimizer_equal,
                        "scaler_values_verified": scaler_equal,
                        "ema_updates": self.ema.updates,
                        "raw_training_weights": "restored full precision, separate from EMA",
                        "selection_scope": "continuation only; compare ancestors separately",
                        "recovery": "epoch boundary; framework EMA/optimizer/scaler restoration",
                        "bitwise_replay": False,
                        "rng_and_dataloader_state": "not restored by pinned framework",
                    },
                )

    return IsolatedPoseTrainer
