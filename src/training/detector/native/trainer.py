"""Pinned framework extension: native loading, explicit shape guards and epoch recovery."""

import json
import os
from collections import defaultdict
from copy import copy

import numpy as np
import torch
from torch.utils.data import DataLoader

from plate_recognition.detection.geometry import box_iou
from plate_recognition.detection.predictions import prediction_arrays
from plate_recognition.detection.resolution import RESIZED_PROFILE, content_wh
from plate_recognition.training.detector.framework.resume import isolated_trainer
from plate_recognition.training.detector.framework.runner import Evidence
from plate_recognition.training.detector.native.data import PROFILE, EpochSampler, collate_native
from plate_recognition.training.plate_detector.data import write_json
from plate_recognition.training.plate_detector.evaluation import evaluate_records


def append(path, row):
    with path.open("a", buffering=1) as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")


def guard_batch(batch, model, phase, output, epoch):
    expected = tuple(batch["img"].shape)
    if expected[2] % 32 or expected[3] % 32:
        raise ValueError("Native batch dimensions are not stride aligned")
    for item in batch["native_metadata"]:
        sh, sw = item["source_hw"]
        resized = item.get("input_profile") == RESIZED_PROFILE
        w, h = content_wh(sw, sh, 960 if resized else None)
        if (
            item["model_input_hw"] != list(expected[2:])
            or item["valid_content_hw"] != [h, w]
            or item["scale_xy"] != [w / sw, h / sh]
        ):
            raise ValueError("Native sampling invariant failed")
    model._native_expected_shape = expected
    model._native_audit = dict(
        phase=phase,
        epoch=epoch,
        input_profile=batch["native_metadata"][0].get("input_profile", PROFILE),
        samples=batch["native_metadata"],
    )


def forward_guard(output):
    def check(model, inputs):
        value = inputs[0]["img"] if isinstance(inputs[0], dict) else inputs[0]
        expected = getattr(model, "_native_expected_shape", None)
        if tuple(value.shape) != expected:
            raise ValueError("Network received an unexpected/resized native input")
        append(
            output / "native-inputs.jsonl",
            dict(model._native_audit, network_input_nchw=list(value.shape)),
        )

    return check


def diagnostics(records, confidence=0.25):
    """Per-target recall/NME; extra outputs cannot be assigned a ground-truth color."""
    groups = defaultdict(lambda: dict(targets=0, localized=0, errors=[]))
    all_found, extra, multi_images, multi_all_found = 0, 0, 0, 0
    for row in records:
        truth, used, matches = row["truth"], set(), {}
        active = sorted(
            (p for p in row["predictions"] if p["score"] >= confidence), key=lambda p: -p["score"]
        )
        for pred in active:
            overlaps = box_iou(np.asarray(pred["bbox"]), [t["bbox"] for t in truth])
            choices = [int(j) for j in np.argsort(-overlaps, kind="stable") if j not in used]
            if choices and overlaps[choices[0]] >= 0.5:
                index = choices[0]
                used.add(index)
                matches[index] = pred
            else:
                extra += 1
        all_found += bool(truth) and len(used) == len(truth)
        if len(truth) > 1:
            multi_images += 1
            multi_all_found += len(used) == len(truth)
        for i, target in enumerate(truth):
            edge = min(
                np.linalg.norm(np.asarray(target["quad"])[1] - target["quad"][0]),
                np.linalg.norm(np.asarray(target["quad"])[2] - target["quad"][1]),
            )
            tags = [
                "all",
                "color:" + target.get("color", "unknown"),
                "multi" if len(truth) > 1 else "single",
                "small_native_lt32" if edge < 32 else "native_ge32",
            ]
            for tag in tags:
                group = groups[tag]
                group["targets"] += 1
                if i in matches:
                    group["localized"] += 1
                    diagonal = np.linalg.norm(np.asarray(target["bbox"])[2:] - target["bbox"][:2])
                    group["errors"].append(
                        float(
                            np.linalg.norm(
                                np.asarray(matches[i]["quad"]) - target["quad"], axis=1
                            ).mean()
                            / diagonal
                        )
                    )
    result = {
        k: dict(
            targets=v["targets"],
            localized=v["localized"],
            recall=v["localized"] / v["targets"],
            corner_nme=float(np.mean(v["errors"])) if v["errors"] else None,
        )
        for k, v in groups.items()
    }
    return dict(
        confidence=confidence,
        groups=result,
        all_found_positive_images=all_found,
        multi_images=multi_images,
        multi_all_found=multi_all_found,
        multi_all_found_rate=multi_all_found / multi_images if multi_images else None,
        unmatched_outputs=extra,
        matching="confidence-ranked bbox IoU>=0.5",
        color_basis="source annotation or CCPD source-derived, not color classifier",
    )


class NativeEvidence(Evidence):
    def setup(self, trainer):
        super().setup(trainer)
        strides = trainer.model.model[-1].stride.detach().cpu().tolist()
        if max(strides) != 32:
            raise ValueError("Reviewed native loader requires maximum feature stride32")
        write_json(
            self.output / "native-architecture.json",
            dict(
                head_feature_strides=strides,
                input_profile=(
                    RESIZED_PROFILE
                    if getattr(trainer.train_loader.dataset, "long_edge", None) == 960
                    else PROFILE
                ),
                resizing=getattr(trainer.train_loader.dataset, "long_edge", None) is not None,
                tiling=False,
                explicit_long_edge=getattr(trainer.train_loader.dataset, "long_edge", None),
                hidden_resize=False,
            ),
        )
        self.hook = trainer.model.register_forward_pre_hook(forward_guard(self.output))

    def epoch_start(self, trainer):
        sampler = trainer.train_loader.native_sampler
        sampler.epoch = int(trainer.epoch)
        trainer.train_loader.dataset.augmentation_epoch = int(trainer.epoch) + 1
        indices = sampler.indices()
        write_json(
            self.output / f"sampling-epoch-{trainer.epoch + 1:03d}.json",
            dict(
                epoch=trainer.epoch + 1,
                **sampler.summary(),
                image_ids=[trainer.train_loader.dataset.rows[i]["id"] for i in indices],
            ),
        )
        self.batch = 0
        self.step = int(trainer.epoch) * len(trainer.train_loader)

    def epoch_end(self, trainer):
        if trainer.epoch not in self.logged_epochs:
            super().epoch_end(trainer)


def trainer_factory(
    output, datasets, evidence, fingerprint, sampling, stop_after_epoch=None, fixture_model=None
):
    from ultralytics.models.yolo.pose import PoseValidator

    Base = isolated_trainer(output)

    class NativeValidator(PoseValidator):
        def __call__(self, trainer=None, model=None, *args, **kwargs):
            if trainer is None:
                raise ValueError(
                    "Use explicit native validation; implicit framework final validation disabled"
                )
            self.native_epoch = int(trainer.epoch) + 1
            self.guard_model = trainer.ema.ema if trainer.ema else trainer.model
            handle = self.guard_model.register_forward_pre_hook(forward_guard(output))
            try:
                return super().__call__(trainer, model, *args, **kwargs)
            finally:
                handle.remove()
                for name in ("_native_audit", "_native_expected_shape"):
                    if hasattr(self.guard_model, name):
                        delattr(self.guard_model, name)

        def init_metrics(self, model):
            super().init_metrics(model)
            self.native_records = []
            self.record_dir = output / "validation" / f"epoch-{self.native_epoch:04d}"
            self.record_dir.mkdir(parents=True, exist_ok=False)

        def preprocess(self, batch):
            shape = tuple(batch["img"].shape)
            batch = super().preprocess(batch)
            if getattr(self.guard_model, "_native_channels_last", False):
                batch["img"] = batch["img"].contiguous(memory_format=torch.channels_last)
            if tuple(batch["img"].shape) != shape:
                raise ValueError("Validation unexpectedly resized native input")
            guard_batch(batch, self.guard_model, "validation", output, self.native_epoch)
            return batch

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            records = []
            for (boxes, corners, scores), meta in zip(
                prediction_arrays(preds), batch["native_metadata"], strict=True
            ):
                h, w = meta["source_hw"]
                sx, sy = meta["scale_xy"]
                boxes = boxes / np.asarray([sx, sy, sx, sy])
                corners = corners.copy()
                corners[..., :2] /= np.asarray([sx, sy])
                if not all(np.isfinite(v).all() for v in (boxes, corners, scores)):
                    raise FloatingPointError("Nonfinite native validation predictions")
                found = []
                for box, quad, score in zip(boxes, corners, scores, strict=True):
                    box = np.clip(box, [0, 0, 0, 0], [w, h, w, h])
                    if box[2] > box[0] and box[3] > box[1]:
                        found.append(
                            dict(bbox=box.tolist(), quad=quad[:, :2].tolist(), score=float(score))
                        )
                row = dict(
                    id=meta["id"], width=w, height=h, truth=meta["objects"], predictions=found
                )
                self.native_records.append(row)
                records.append(json.dumps(row, allow_nan=False) + "\n")
            # Keep identical per-image JSONL, with a single open/write per physical batch.
            with (self.record_dir / "records.jsonl").open("a") as stream:
                stream.writelines(records)

        def get_stats(self):
            stats = super().get_stats()
            common = evaluate_records(self.native_records, 0.25)
            strata = diagnostics(self.native_records)
            write_json(self.record_dir / "common-metrics.json", common)
            write_json(self.record_dir / "strata.json", strata)
            stats.update(
                {
                    "native/ap50": common["ap50"],
                    "native/ap50_95": common["ap50_95"],
                    "native/recall": common["recall"],
                    "native/precision": common["precision"],
                    "fitness": common["ap50_95"] or 0.0,
                }
            )
            if common["corner_nme"] is not None:
                stats["native/corner_nme"] = common["corner_nme"]
            return {k: v for k, v in stats.items() if v is not None}

    class NativeTrainer(Base):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return super().get_model(
                cfg, weights if weights is not None else fixture_model, verbose
            )

        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
            if rank not in (-1, 0):
                raise ValueError("Native trainer supports single-device execution only")
            dataset = datasets[mode]
            # Framework normally doubles val batch size; native val never exceeds TRAIN batch.
            size = min(batch_size, self.args.batch)
            sampler = EpochSampler(dataset, self.args.seed, sampling) if mode == "train" else None
            loader = DataLoader(
                dataset,
                batch_size=size,
                sampler=sampler,
                shuffle=False,
                num_workers=0,
                collate_fn=collate_native,
            )
            loader.native_sampler = sampler
            # Reuse Evidence's quota-aware sample accounting without touching legacy runners.
            if mode == "train":
                loader.quota_sampler = sampler
            loader.reset = lambda: None  # Standard DataLoader creates a fresh iterator each epoch.
            return loader

        def preprocess_batch(self, batch):
            if self.args.multi_scale:
                raise ValueError("Framework multi_scale resizes images and is forbidden")
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = value.to(self.device, non_blocking=self.device.type == "cuda")
            batch["img"] = batch["img"].float() / 255
            guard_batch(batch, self.model, "train", output, self.epoch + 1)
            return batch

        def get_validator(self):
            self.loss_names = "box_loss", "pose_loss", "kobj_loss", "cls_loss", "dfl_loss"
            return NativeValidator(
                self.test_loader,
                save_dir=self.save_dir,
                args=copy(self.args),
                _callbacks=self.callbacks,
            )

        def save_model(self):
            # Persist the completed-epoch evidence before committing its recovery checkpoint.
            evidence.epoch_end(self)
            super().save_model()
            path = self.wdir / "recovery.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            state["native_input_profile"] = (
                RESIZED_PROFILE
                if getattr(self.train_loader.dataset, "long_edge", None) == 960
                else PROFILE
            )
            state["native_fingerprint"] = fingerprint
            temporary = path.with_suffix(".native.tmp")
            torch.save(state, temporary)
            os.replace(temporary, path)

        def final_eval(self):
            write_json(
                output / "final-validation-policy.json",
                dict(
                    policy="All epochs used native validator; no implicit AutoBackend revalidation",
                    best_selection="common bbox AP50_95; inspect corner/strata before promotion",
                ),
            )

        def _handle_nan_recovery(self, epoch):
            if not torch.isfinite(self.loss).all():
                raise FloatingPointError("Nonfinite loss; use explicit hash-pinned native recovery")
            return False

    def stop(trainer):
        if stop_after_epoch and trainer.epoch + 1 >= stop_after_epoch:
            trainer.stop = True

    return NativeTrainer, stop
