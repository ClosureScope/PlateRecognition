"""Pinned task datasets and native-grid, TRAIN-only appearance augmentation."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from plate_recognition.paths import transform
from plate_recognition.training.data.artifacts import sha
from plate_recognition.training.data.disk_rows import DiskRows
from plate_recognition.training.data.ocr_sampling import OCREpochSampler
from plate_recognition.training.recognition.data import LineCollator, SyntheticRelease, safe_path

from .release import COLORS, load, sha_text


class TaskDataset(Dataset):
    read_rgb = SyntheticRelease.read_rgb

    def __init__(self, job, split):
        job = transform(job, expand=True)
        self.root = Path(job["data_root"]).resolve()
        self.task, self.stage, self.job = job["task"], job["stage"], job
        policy = job["final_data"]
        self.meta, rows, parents = load(
            self.root,
            policy["release_sha256"],
            allow_fixtures=job.get("allow_debug_fixtures", False),
        )
        if split not in ("train", "validation"):
            raise ValueError("Training jobs consume TRAIN/VAL only")
        self.rows = DiskRows.create(
            (r for r in rows if r["task"] == self.task and r["split"] == split),
            dict(
                schema="final-real-task-rows-1",
                root=str(self.root),
                release_sha256=policy["release_sha256"],
                task=self.task,
                split=split,
            ),
        )
        self.vocabulary = self.meta["vocabulary"] if self.task == "line_ocr" else []
        self.classes = list(COLORS) if self.task == "plate_color" else []
        self.split = split
        self.real_count = len(self.rows)
        if not self.rows:
            raise ValueError("Empty task dataset")
        for row in self.rows:
            if (
                row.get("synthetic") is not False
                or row.get("layout") != "single"
                or row.get("color_family") not in COLORS
            ):
                raise ValueError("Final real rows must be ordinary single-row plates")
            if self.task == "line_ocr":
                if (
                    not row.get("text")
                    or set(row["text"]) - set(self.vocabulary)
                    or row["text"] != row.get("row_text")
                    or row["text"] != row.get("plate_text")
                    or row.get("row_count") != 1
                    or row.get("row_index") != 0
                ):
                    raise ValueError("Real OCR must preserve its nonempty author transcription")
        self.fingerprint = dict(
            schema="final-job-dataset-1",
            task=self.task,
            split=split,
            manifest_sha256=policy["release_sha256"],
            records_sha256=self.meta["records_sha256"],
            split_manifest_sha256=self.meta["split_manifest_sha256"],
            real_count=self.real_count,
        )
        if self.task == "line_ocr" and split == "train":
            pool = policy["ocr_pool"]
            self.pool_root = Path(pool["path"]).resolve()
            self.sampler = OCREpochSampler.from_pool(self.pool_root, pool["manifest_sha256"])
            manifest = json.loads((self.pool_root / "manifest.json").read_text())
            if (
                manifest["split_manifest_sha256"] != self.meta["split_manifest_sha256"]
                or self.sampler.parents != parents
                or manifest["config_sha256"] != pool["config_sha256"]
                or self.sampler.config["seed"] != job["seed"]
                or self.sampler.config["real_province_caps"]
                != job["fixed_pool_sampling"]["province_parents"]
            ):
                raise ValueError("OCR pool differs from the crop split/TRAIN parents/config")
            # The independent regeneration receipt is mandatory for generated training jobs.
            receipt_path = self.pool_root / "reproduction.json"
            if sha(receipt_path) != pool["reproduction_sha256"]:
                raise ValueError("OCR pool reproduction receipt changed")
            receipt = json.loads(receipt_path.read_text())
            if (
                receipt.get("passed") is not True
                or receipt.get("manifest_sha256") != pool["manifest_sha256"]
                or receipt.get("png_files_byte_identical") is not True
            ):
                raise ValueError("Independently reproduced OCR pool required")
            real_lookup = {r["parent_plate_id"]: i for i, r in enumerate(self.rows)}
            if len(real_lookup) != len(parents) or set(real_lookup) != {p["id"] for p in parents}:
                raise ValueError("Real crop parent IDs do not exactly match the OCR pool")
            for p in parents:
                r = self.rows[real_lookup[p["id"]]]
                if r["text"] != p["text"] or r["crop_dimensions"] != p["dimensions"]:
                    raise ValueError("Real crop text/dimensions differ from TRAIN reference")
            real_rows = self.rows

            def combined_rows():
                yield from real_rows
                for original in self.sampler_rows():
                    row = dict(
                        original,
                        group_id="synthetic:" + original["synthetic_family_id"],
                        layout="single",
                        parent_layout="single",
                        sample_unit="text_line",
                        row_text=original["text"],
                        row_box_in_parent=original["parent_row_box"],
                    )
                    SyntheticRelease.validate_record(self, row)
                    if row["sha256"] != manifest["images_sha256"].get(row["path"]):
                        raise ValueError("Synthetic row/image identity differs from pool manifest")
                    yield row

            self.fingerprint.update(
                pool_manifest_sha256=pool["manifest_sha256"],
                reproduction_sha256=pool["reproduction_sha256"],
                sampling_identity=self.sampler.identity,
            )
            self.rows = DiskRows.create(combined_rows(), self.fingerprint)
        self.fingerprint["selected_records"] = len(self.rows)

    def __getstate__(self):
        # Sampling is performed in the parent process; workers need only indexed
        # rows, image roots and augmentation configuration.
        return {k: v for k, v in self.__dict__.items() if k not in ("sampler", "meta")}

    def sampler_rows(self):
        from plate_recognition.training.data.split_raw import iter_rows

        return iter_rows(self.pool_root / "records.jsonl")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        index, epoch = index if isinstance(index, tuple) else (index, 1)
        row = dict(self.rows[index])
        root = self.root if index < self.real_count else self.pool_root
        # Both real and synthetic crops are hash checked on every actual pixel read.
        path = safe_path(root, row["path"])
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError("Final training image bytes changed")
        from PIL import Image

        with Image.open(io.BytesIO(content)) as image:
            if image.mode != "RGB" or list(image.size) != row["crop_dimensions"]:
                raise ValueError("Native RGB crop dimensions changed")
            image = image.copy()
        if self.split == "train" and row["synthetic"] and self.job["dynamic_synthetic"]:
            from plate_recognition.training.synthetic_augmentation import apply_clean

            rgb, metadata = apply_clean(
                image,
                row,
                row["render_metadata"],
                self.job["seed"],
                epoch,
                row["parent_plate_id"],
                draw_token=0,
            )
            row["dynamic_augmentation"] = metadata
        else:
            rgb = np.array(image)
            if self.split == "train" and self.job["augment"]:
                from plate_recognition.training.augmentation import augment

                seed = int(sha_text([self.job["seed"], epoch, row["id"]])[:16], 16)
                rgb, row["dynamic_augmentation"] = augment(rgb, seed, self.job["augmentation"])
        if list(rgb.shape[1::-1]) != row["crop_dimensions"]:
            raise ValueError("Augmentation changed the native pixel grid")
        return rgb, row


class OCRCollator(LineCollator):
    """Add CTC blank extent with padding for repeated labels; preserve native pixels."""

    def __call__(self, items):
        padded = []
        for rgb, row in items:
            text = row["text"]
            steps = len(text) + sum(a == b for a, b in zip(text, text[1:], strict=False))
            width = max(rgb.shape[1], 4 * steps)
            if width > rgb.shape[1]:
                # Normalized zero padding, matching the downstream batch canvas.
                canvas = np.full((rgb.shape[0], width, 3), 127.5, dtype=np.float32)
                canvas[:, : rgb.shape[1]] = rgb
                rgb = canvas
            padded.append((rgb, row))
        images, sizes, targets, lengths, rows = super().__call__(padded)
        for row in rows:
            row["valid_content_dimensions"] = list(row["crop_dimensions"])
            row["input_resize"] = False
        return images, sizes, targets, lengths, rows


def collate_color(items):
    """Native RGB batching with class targets; no OCR input scaling."""
    import torch

    from plate_recognition.recognition.color.inputs import collate_rgb

    batch = collate_rgb([rgb for rgb, _ in items])
    rows = [{**r, **d} for (_, r), d in zip(items, batch.dimensions, strict=True)]
    return batch.images, batch.sizes, torch.tensor([r["color_index"] for r in rows]), None, rows
