"""Shared YOLO evidence and initialization helpers for the final P2 trainer."""

import contextlib
import csv
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from plate_recognition.training.plate_detector.data import sha256, write_json

FIELDS = [
    "run_id",
    "event",
    "epoch",
    "global_step",
    "elapsed_seconds",
    "learning_rate",
    "learning_rates",
    "train_samples",
    "validation_samples",
    "train_loss",
    "train_box",
    "train_pose",
    "train_kobj",
    "train_cls",
    "train_dfl",
    "val_loss",
    "box_ap50",
    "box_ap50_95",
    "pose_ap50",
    "pose_ap50_95",
    "fitness",
    "framework_metrics",
]


def number(value):
    if value is None:
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def resolve_device(value):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    if value == "cpu":
        return "cpu"
    if not re.fullmatch(r"cuda(?::[0-9]+)?", value):
        raise ValueError("Device must be cpu, auto, cuda or cuda:N")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable; use native GPU terminal")
    index = int(value.partition(":")[2] or 0)
    if index >= torch.cuda.device_count():
        raise ValueError("CUDA index out of range")
    return str(index)


def initialization(descriptor):
    descriptor = Path(descriptor).resolve()
    meta = json.loads(descriptor.read_text())
    if (
        meta.get("schema") != "generic-pretraining-weight-1"
        or meta.get("model") != "yolo11s-pose"
        or meta.get("pretraining_dataset") != "COCO keypoints 2017"
        or not meta.get("license")
    ):
        raise ValueError("Explicit official generic COCO initialization descriptor required")
    url = meta.get("source_url", "")
    if not url.startswith(
        "https://github.com/ultralytics/assets/releases/download/"
    ) or not url.endswith("/yolo11s-pose.pt"):
        raise ValueError("Generic weights must identify the official Ultralytics asset")
    from plate_recognition.paths import location

    weight = location("generic_weights")
    if not weight.is_file():
        raise ValueError("Missing configured generic initialization weight")
    if sha256(weight) != meta["sha256"]:
        raise ValueError("Generic weight SHA-256 mismatch")
    return weight, {**meta, "descriptor_sha256": sha256(descriptor)}


class Evidence:
    """Flush fixed-column CSV/JSONL at completed batch and validation boundaries."""

    def __init__(self, output, source_state, resume_plan=None, source_keypoints=17):
        self.output, self.source_state = Path(output), source_state
        self.started, self.step, self.batch = time.monotonic(), 0, 0
        self.logged_epochs = set()
        self.resume_plan = resume_plan
        self.source_keypoints = 4 if resume_plan else source_keypoints
        self.elapsed_offset = resume_plan["elapsed_offset"] if resume_plan else 0
        self.step = resume_plan["initial_global_step"] if resume_plan else 0

    def record(self, trainer, event):
        if trainer.device.type == "cuda":
            torch.cuda.synchronize(trainer.device)
        row = dict.fromkeys(FIELDS)
        row.update(
            run_id=self.output.name,
            event=event,
            epoch=int(trainer.epoch) + 1,
            global_step=self.step,
            elapsed_seconds=self.elapsed_offset + time.monotonic() - self.started,
            learning_rate=number(trainer.optimizer.param_groups[0]["lr"]),
            learning_rates=json.dumps(
                [number(group["lr"]) for group in trainer.optimizer.param_groups]
            ),
        )
        training_data = getattr(trainer.train_loader, "dataset", None)
        validation_data = getattr(getattr(trainer, "test_loader", None), "dataset", None)
        if training_data is not None:
            quota = getattr(trainer.train_loader, "quota_sampler", None)
            total = len(quota) if quota is not None else len(training_data)
            size = getattr(trainer, "batch_size", None)
            row["train_samples"] = (
                total
                if event == "epoch"
                else min(size, total - (self.batch - 1) * size)
                if size is not None
                else None
            )
        if event == "epoch" and validation_data is not None:
            row["validation_samples"] = len(validation_data)
        values = (
            getattr(trainer, "loss_items", None)
            if event == "batch"
            else getattr(trainer, "tloss", None)
        )
        if values is not None:
            values = np.asarray(
                values.detach().cpu() if hasattr(values, "detach") else values
            ).reshape(-1)
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite training loss components")
            row["train_loss"] = number(values.sum())
            for name, value in zip(trainer.loss_names, values, strict=True):
                key = "train_" + name.removesuffix("_loss")
                if key in row:
                    row[key] = number(value)
        if event == "epoch":
            metrics = {k: number(v) for k, v in (trainer.metrics or {}).items()}
            row.update(
                box_ap50=metrics.get("metrics/mAP50(B)"),
                box_ap50_95=metrics.get("metrics/mAP50-95(B)"),
                pose_ap50=metrics.get("metrics/mAP50(P)"),
                pose_ap50_95=metrics.get("metrics/mAP50-95(P)"),
                fitness=number(getattr(trainer, "fitness", None)),
                framework_metrics=json.dumps(metrics, sort_keys=True, allow_nan=False),
            )
            losses = [v for k, v in metrics.items() if k.startswith("val/") and v is not None]
            row["val_loss"] = sum(losses) if losses else None
        for filename in ("metrics.jsonl", "metrics.csv"):
            path = self.output / filename
            exists = path.exists()
            with path.open("a", newline="") as stream:
                if filename.endswith("jsonl"):
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                else:
                    writer = csv.DictWriter(stream, fieldnames=FIELDS)
                    if not exists:
                        writer.writeheader()
                    writer.writerow(row)
                stream.flush()
                os.fsync(stream.fileno())

    def setup(self, trainer):
        model = trainer.model
        head = model.model[-1]
        if list(head.kpt_shape) != [4, 3] or head.nc != 1:
            raise ValueError("Trainer did not adapt to one plate class/four corners")
        criterion = model.init_criterion()
        sigmas = criterion.keypoint_loss.sigmas.detach().cpu().numpy()
        if not np.allclose(sigmas, [0.25] * 4, rtol=0, atol=1e-7):
            raise ValueError("Unexpected four-corner loss sigma; human COCO sigmas forbidden")
        model.criterion = criterion
        target = model.state_dict()
        compatible = [
            k for k, v in self.source_state.items() if k in target and v.shape == target[k].shape
        ]
        equal = [
            k
            for k in compatible
            if torch.equal(self.source_state[k].float(), target[k].detach().cpu().float())
        ]
        if len(equal) != len(compatible):
            raise ValueError(
                "Shape-compatible initialization tensors were not transferred unchanged"
            )
        incompatible = [
            k
            for k in target
            if k not in self.source_state or target[k].shape != self.source_state[k].shape
        ]
        parameters = dict(model.named_parameters())
        write_json(
            self.output / "initialization-transfer.json",
            {
                "source_keypoints": self.source_keypoints,
                "target_keypoints": 4,
                "compatible_state_tensors": compatible,
                "equal_before_training_state_tensors": equal,
                "reinitialized_target_state_tensors": incompatible,
                "compatible_elements": sum(target[k].numel() for k in compatible),
                "reinitialized_elements": sum(target[k].numel() for k in incompatible),
                "compatible_parameter_elements": sum(
                    parameters[k].numel() for k in compatible if k in parameters
                ),
                "reinitialized_parameter_elements": sum(
                    parameters[k].numel() for k in incompatible if k in parameters
                ),
                "criterion": "Ultralytics v8PoseLoss: uniform nonhuman four-point sigma",
                "keypoint_sigmas": sigmas.tolist(),
                "physical_plate_oks_calibration": "NOT VALIDATED; use common corner NME separately",
            },
        )

    def epoch_start(self, trainer):
        sampler = getattr(trainer.train_loader, "quota_sampler", None)
        if sampler is not None:
            sampler.epoch = int(trainer.epoch)
            trainer.train_loader.reset()
            indices = sampler.indices()
            write_json(
                self.output / f"sampling-epoch-{sampler.epoch + 1:03d}.json",
                dict(
                    epoch=sampler.epoch + 1,
                    counts=sampler.counts(),
                    image_sha256=[
                        Path(trainer.train_loader.dataset.im_files[i]).stem for i in indices
                    ],
                ),
            )
        self.batch = 0
        self.step = int(trainer.epoch) * len(trainer.train_loader)

    def batch_end(self, trainer):
        self.batch += 1
        self.step += 1
        self.record(trainer, "batch")

    def epoch_end(self, trainer):
        if trainer.epoch in self.logged_epochs:
            # Pinned framework invokes this again after final best-checkpoint validation.
            write_json(
                self.output / "final-framework-validation.json",
                {
                    "epoch": int(trainer.epoch) + 1,
                    "metrics": {k: number(v) for k, v in (trainer.metrics or {}).items()},
                    "scope": "Final framework revalidation, not another training epoch",
                },
            )
            return
        self.logged_epochs.add(trainer.epoch)
        self.record(trainer, "epoch")
        write_json(
            self.output / "framework-selection.json",
            {
                "epoch": int(trainer.epoch) + 1,
                "fitness": number(trainer.fitness),
                "best_fitness": number(trainer.best_fitness),
                "criterion": "Ultralytics PoseMetrics fitness, NOT common AP50_95",
                "common_evaluation": "Separate common export and epoch candidate selection",
            },
        )


@contextlib.contextmanager
def no_plot_font_preflight(module=None):
    """Skip only the unused font check in pinned no-plot dataset setup; restore always."""
    if module is None:
        import ultralytics.data.utils as module
    original = module.check_font
    module.check_font = lambda *args, **kwargs: None
    try:
        yield
    finally:
        module.check_font = original


def plot(args):
    """Rebuild plots only from persisted epoch rows, without models or image data."""
    from PIL import Image, ImageDraw

    with (args.run / "metrics.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["event"] == "epoch"]
    if not rows:
        raise ValueError("No measured epoch rows; no curve can be produced")
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, keys, title in (
        ("loss.png", ("train_loss", "val_loss"), "YOLO11 actual framework weighted losses"),
        (
            "framework-ap.png",
            ("box_ap50", "box_ap50_95", "pose_ap50", "pose_ap50_95"),
            "Framework AP (not common all-points AP)",
        ),
    ):
        image = Image.new("RGB", (1000, 650), "white")
        draw = ImageDraw.Draw(image)
        draw.text((70, 25), title, fill="black")
        series = {
            key: [(int(r["epoch"]), float(r[key]) if r[key] else None) for r in rows]
            for key in keys
        }
        finite = [v for values in series.values() for _, v in values if v is not None]
        xmax = max(2, max(int(r["epoch"]) for r in rows))
        ymax = max(finite, default=1.0) * 1.05 or 1.0
        draw.line((80, 70, 80, 530, 950, 530), fill="black", width=2)
        for i in range(6):
            y = 530 - i / 5 * 460
            draw.line((80, y, 950, y), fill="#dddddd")
            draw.text((10, y), f"{ymax * i / 5:.3g}", fill="black")
        for index, (key, values) in enumerate(series.items()):
            color = ("#205ca5", "#c43226", "#23743b", "#8e3d92")[index]
            points = []
            for epoch, value in values:
                if value is None:
                    if len(points) > 1:
                        draw.line(points, fill=color, width=2)
                    points = []
                    continue
                xy = (80 + (epoch - 1) / (xmax - 1) * 870, 530 - value / ymax * 460)
                points.append(xy)
                draw.ellipse((xy[0] - 2, xy[1] - 2, xy[0] + 2, xy[1] + 2), fill=color)
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
            draw.text((80 + index % 2 * 430, 570 + index // 2 * 25), key, fill=color)
        draw.text((850, 540), f"epoch 1..{xmax}", fill="black")
        image.save(args.output / filename)
    write_json(
        args.output / "figure-sources.json",
        {
            "source": str(args.run / "metrics.csv"),
            "sha256": sha256(args.run / "metrics.csv"),
            "epoch_rows": len(rows),
            "smoothing": "NONE",
            "missing_values": "gaps; never interpolated",
        },
    )
