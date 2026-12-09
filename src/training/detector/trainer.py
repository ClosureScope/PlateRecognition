"""Shape-only grouping; exact native pixels, original validators and optimizer state."""

import csv
import json
import os
import shutil
import time

import numpy as np
import torch

from plate_recognition.training.control import PassiveScheduler, TrainingControl
from plate_recognition.training.detector.framework.runner import FIELDS as BASE_FIELDS
from plate_recognition.training.detector.framework.runner import number
from plate_recognition.training.detector.native.data import EpochSampler
from plate_recognition.training.detector.native.loading import native_loader
from plate_recognition.training.detector.native.trainer import NativeEvidence as OriginalEvidence
from plate_recognition.training.detector.native.trainer import append
from plate_recognition.training.detector.native.trainer import trainer_factory as original_factory
from plate_recognition.training.plate_detector.data import sha256, write_json

from .policy import ShapeBatches

FIELDS = [*BASE_FIELDS, "native_ap50", "native_ap50_95", "optimizer_step"]


def trainer_factory(
    output,
    datasets,
    evidence,
    fingerprint,
    sampling,
    policy,
    stop_after_epoch=None,
    fixture_model=None,
    control_settings=None,
    validation_batch_size=1,
    input_workers=0,
    input_prefetch=2,
    channels_last=False,
    cudnn_benchmark=False,
    precision="fp32",
):
    Original, stop = original_factory(
        output, datasets, evidence, fingerprint, sampling, stop_after_epoch, fixture_model
    )

    class BatchedTrainer(Original):
        def _setup_train(self):
            from plate_recognition.detection.execution import (
                apply_precision,
                configure_execution,
            )

            super()._setup_train()
            settings = configure_execution(precision, channels_last, cudnn_benchmark)
            apply_precision(self.model, precision)
            if self.ema:
                apply_precision(self.ema.ema, precision)
            if channels_last:
                self.model.to(memory_format=torch.channels_last)
                self.model._native_channels_last = True
                if self.ema:
                    self.ema.ema.to(memory_format=torch.channels_last)
                    self.ema.ema._native_channels_last = True
            write_json(output / "execution.json", settings)

        def _setup_scheduler(self):
            if control_settings is None:
                return super()._setup_scheduler()
            self.control = TrainingControl(control_settings)
            self.scheduler = PassiveScheduler()
            self.lf = lambda epoch: 1.0

        def resume_training(self, ckpt):
            super().resume_training(ckpt)
            if control_settings and self.resume:
                self.control.load_state_dict(ckpt["training_control"])
                if self.control.stopped:
                    raise ValueError("This dynamic stage already stopped; use its best checkpoint")
                parent_best = evidence.resume_plan["parent"] / "framework/weights/best.pt"
                if sha256(parent_best) != ckpt["control_best_sha256"]:
                    raise ValueError("Parent dynamic best checkpoint changed")
                self.wdir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(parent_best, self.best)
                self.best_fitness = self.control.checkpoint_best

        def validate(self):
            metrics, fitness = super().validate()
            if control_settings:
                # Explicit common native box AP50:95, not pose AP or a fitness mixture.
                value = metrics["native/ap50_95"]
                self.control_decision = self.control.step(
                    {"map50_95": value, "bbox_map50_95": value}, self.epoch + 1, self.optimizer
                )
                self.best_fitness = self.control.checkpoint_best
                self.stop |= self.control.stopped
                append(output / "training-control.jsonl", self.control_decision)
            return metrics, fitness

        def save_model(self):
            if control_settings is None:
                return super().save_model()
            # Preserve threshold-selected best against framework tie/max-fitness selection.
            backup = self.best.with_suffix(".control-backup.pt")
            if self.best.exists():
                os.replace(self.best, backup)
            try:
                super().save_model()
            finally:
                if backup.exists():
                    os.replace(backup, self.best)
            recovery = self.wdir / "recovery.pt"
            state = torch.load(recovery, map_location="cpu", weights_only=False)
            state["training_control"] = self.control.state_dict()
            if self.control_decision["checkpoint_improved"]:
                temp_best = self.best.with_suffix(".control.tmp")
                torch.save(state, temp_best)
                os.replace(temp_best, self.best)
            state["control_best_sha256"] = sha256(self.best)
            temporary = recovery.with_suffix(".control.tmp")
            torch.save(state, temporary)
            os.replace(temporary, recovery)

        def final_eval(self):
            super().final_eval()
            if control_settings:
                chosen = torch.load(self.best, map_location="cpu", weights_only=False)
                best_model = chosen["ema"].float()
                self.model.load_state_dict(best_model.state_dict(), strict=True)
                self.ema.ema.load_state_dict(best_model.state_dict(), strict=True)
                write_json(
                    output / "selection.json",
                    dict(
                        monitor=self.control.checkpoint_settings["monitor"],
                        mode=self.control.checkpoint_settings["mode"],
                        selected_checkpoint="framework/weights/best.pt",
                        best_epoch=self.control.checkpoint_best_epoch,
                        best_value=self.control.checkpoint_best,
                        best_sha256=sha256(self.best),
                        completed_epochs=self.control.epoch,
                        stop_reason=self.control.stop_reason,
                        restored_best=True,
                        training_control=self.control.state_dict(),
                    ),
                )

        def check_resume(self, overrides):
            super().check_resume(overrides)
            if self.resume:
                self.args.batch = overrides["batch"]
                self.args.nbs = overrides["nbs"]

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
            if rank not in (-1, 0):
                raise ValueError("Single GPU only")
            dataset = datasets[mode]
            sampler = EpochSampler(dataset, self.args.seed, sampling if mode == "train" else None)
            active_policy = (
                policy
                if mode == "train"
                else {
                    **policy,
                    "batches": {
                        key: min(value, validation_batch_size)
                        for key, value in policy["batches"].items()
                    },
                }
            )
            batches = ShapeBatches(sampler, dataset, active_policy)
            loader = native_loader(
                dataset,
                batches,
                workers=input_workers,
                prefetch=input_prefetch,
                pin_memory=self.device.type == "cuda",
            )
            loader.native_sampler = sampler
            if mode == "train":
                loader.quota_sampler = sampler
            loader.reset = lambda: None
            return loader

        def preprocess_batch(self, batch):
            self.native_loader_wait = batch.pop("native_loader_wait_seconds", 0.0)
            self.native_compute_started = time.perf_counter()
            batch = super().preprocess_batch(batch)
            if channels_last:
                batch["img"] = batch["img"].contiguous(memory_format=torch.channels_last)
            self.native_physical_batch = batch["img"].shape[0]
            self.native_seen += self.native_physical_batch
            self.native_pending += self.native_physical_batch
            if self.native_pending > policy["effective_batch"]:
                raise ValueError("Optimizer sample budget exceeded")
            last = self.native_seen == len(self.train_loader.native_sampler)
            # Pinned Ultralytics caches nb from epoch 1. Shape regrouping can
            # increase later epoch lengths, so ni-last_opt_step may be negative
            # at the next epoch boundary. Use an explicit gate on its comparison:
            # finite ni differences always pass -inf and never pass +inf.
            # This is assigned after setup's weight-decay scaling and warmup.
            self.accumulate = (
                -float("inf")
                if self.native_pending == policy["effective_batch"] or last
                else float("inf")
            )
            return batch

        def optimizer_step(self):
            samples = self.native_pending
            super().optimizer_step()
            append(
                output / "optimizer-steps.jsonl",
                dict(
                    epoch=int(self.epoch) + 1,
                    optimizer_step=self.ema.updates,
                    samples=samples,
                    physical_batch=self.native_physical_batch,
                    epoch_samples_seen=self.native_seen,
                    precision=precision,
                ),
            )
            self.native_pending = 0

    return BatchedTrainer, stop


class NativeEvidence(OriginalEvidence):
    def sync_metrics(self):
        for name in ("metrics.jsonl", "metrics.csv"):
            path = self.output / name
            if path.exists():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())

    def setup(self, trainer):
        super().setup(trainer)
        actual = trainer.model.model[-1].stride.detach().cpu().tolist()
        if actual != getattr(self, "expected_strides", actual):
            raise ValueError("Actual pose head strides differ from selected architecture")

    def epoch_start(self, trainer):
        previous = self.step
        super().epoch_start(trainer)
        self.step = previous
        trainer.native_seen = trainer.native_pending = 0
        trainer.optimizer.zero_grad(set_to_none=True)

    def record(self, trainer, event):
        values = (
            getattr(trainer, "loss_items", None)
            if event == "batch"
            else getattr(trainer, "tloss", None)
        )
        # The required loss copy already waits for preceding work on the training
        # stream. Avoid an additional device-wide barrier on every physical batch.
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu()
        if event == "batch":
            append(
                self.output / "input-timing.jsonl",
                dict(
                    epoch=int(trainer.epoch) + 1,
                    global_step=self.step,
                    samples=trainer.native_physical_batch,
                    input_wait_seconds=getattr(trainer, "native_loader_wait", None),
                    preprocess_compute_seconds=time.perf_counter()
                    - getattr(trainer, "native_compute_started", time.perf_counter()),
                    compute_definition=(
                        "preprocess through batch-end loss host copy; includes guards/logs"
                    ),
                ),
            )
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
            optimizer_step=getattr(getattr(trainer, "ema", None), "updates", None),
        )
        row["train_samples"] = (
            len(trainer.train_loader.native_sampler)
            if event == "epoch"
            else trainer.native_physical_batch
        )
        if event == "epoch":
            row["validation_samples"] = len(trainer.test_loader.dataset)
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
                native_ap50=metrics.get("native/ap50"),
                native_ap50_95=metrics.get("native/ap50_95"),
                box_ap50=metrics.get("metrics/mAP50(B)"),
                box_ap50_95=metrics.get("metrics/mAP50-95(B)"),
                pose_ap50=metrics.get("metrics/mAP50(P)"),
                pose_ap50_95=metrics.get("metrics/mAP50-95(P)"),
                fitness=number(getattr(trainer, "fitness", None)),
                framework_metrics=json.dumps(metrics, sort_keys=True, allow_nan=False),
            )
            losses = [v for k, v in metrics.items() if k.startswith("val/") and v is not None]
            row["val_loss"] = sum(losses) if losses else None
        now = time.monotonic()
        sync = event == "epoch" or now - getattr(self, "last_metrics_sync", 0.0) >= getattr(
            self, "metrics_sync_seconds", 0.0
        )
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
                if sync:
                    os.fsync(stream.fileno())
        if sync:
            self.last_metrics_sync = now
