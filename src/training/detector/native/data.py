"""Source-image loading, explicit shared resizing and bottom/right batch padding."""

import json
import math
import unicodedata
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from plate_recognition.detection.resolution import RESIZED_PROFILE, resize_scene
from plate_recognition.training.plate_detector.data import PlateDataset, sha256

PROFILE = "native-scene-bottom-right-pad-v1"


def audit_release(selected, mechanics=False):
    """Validate all split metadata; never decode TEST images."""
    selected = Path(selected).resolve()
    descriptor = json.loads(selected.read_text())
    if descriptor.get("schema") == "final-native-detector-release-1":
        from .release import audit_raw_release

        return audit_raw_release(selected)
    if descriptor.get("schema") == "plate-detector-fixture-v1":
        if not mechanics or descriptor.get("debug_only") is not True:
            raise ValueError("Debug fixture requires explicit --mechanics-fixture")
        return dict(
            selection_sha256=sha256(selected),
            version="debug-mechanics-only",
            grouping="fixture only; not real acceptance",
            debug=True,
        )
    if descriptor.get("schema") != "plate-dataset-selection-1":
        raise ValueError(
            "Final admitted selected.json required; downloader selection is not training data"
        )
    root = next(p for p in selected.parents if (p / "setup.py").is_file())
    path = (root / descriptor["manifest"]).resolve()
    if not path.is_relative_to(root) or sha256(path) != descriptor["manifest_sha256"]:
        raise ValueError("Canonical manifest identity changed")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    owners, texts, hashes = {}, {}, set()
    for row in rows:
        if row["sha256"] in hashes:
            raise ValueError("Exact duplicate content remains in admitted manifest")
        hashes.add(row["sha256"])
        group = row.get("group_id")
        if not mechanics and (not group or row.get("group_basis") == "unknown"):
            raise ValueError("Formal native training requires reviewed group identities")
        if group:
            if owners.setdefault(group, row["split"]) != row["split"]:
                raise ValueError("Related group crosses dataset splits")
        for plate in row["plates"]:
            if plate.get("text"):
                text = unicodedata.normalize("NFC", plate["text"]).strip()
                if texts.setdefault(text, row["split"]) != row["split"]:
                    raise ValueError(
                        "Plate identity crosses splits; finish grouped admission first"
                    )
    return dict(
        selection_sha256=sha256(selected),
        manifest_sha256=sha256(path),
        version=descriptor["version"],
        groups=len(owners),
        split_counts={
            s: sum(r["split"] == s for r in rows) for s in ("train", "validation", "test")
        },
        grouping="declared groups + exact hashes + text disjointness checked; "
        "perceptual grouping is upstream admission responsibility",
        debug=False,
    )


class NativeDataset(Dataset):
    def __init__(self, selected, split, limit=None):
        # 32 is an unused compatibility parameter. Never call consumer.__getitem__.
        if (
            json.loads(Path(selected).read_text()).get("schema")
            == "final-native-detector-release-1"
        ):
            from .release import SceneConsumer

            self.consumer = SceneConsumer(selected, split, limit=limit)
        else:
            self.consumer = PlateDataset(Path(selected), split, 32, limit=limit)
        # Final rows already carry complete labels. Sharing this immutable index halves
        # the metadata copied into each spawned worker; fixture adapters retain copies.
        self.rows = (
            self.consumer.rows
            if self.consumer.meta.get("schema") == "final-native-detector-release-1"
            else deepcopy(self.consumer.rows)
        )
        meta = self.consumer.meta.get("selection")
        source_rows = {}
        if meta:
            root = next(p for p in Path(selected).resolve().parents if (p / "setup.py").is_file())
            source_rows = {
                r["sample_id"]: r
                for r in (
                    json.loads(line) for line in (root / meta["manifest"]).read_text().splitlines()
                )
            }
        for row in self.rows:
            original = source_rows.get(row["id"], {})
            for i, obj in enumerate(row["objects"]):
                color = original.get("plates", [{}] * len(row["objects"]))[i].get(
                    "color"
                ) or obj.get("color")
                obj["color"] = color or {"CCPD-Green": "green", "CCPD2019-Base": "blue"}.get(
                    row.get("source_id"), "unknown"
                )
                obj["layout"] = original.get("plates", [{}] * len(row["objects"]))[i].get(
                    "layout", obj.get("layout", "unknown")
                )
        self.im_files = [str(self.consumer.root / r["path"]) for r in self.rows]

    def __len__(self):
        return len(self.rows)

    def pack_worker_rows(self):
        """Use authenticated local disk metadata in spawned workers, retaining parent APIs."""
        import hashlib

        from plate_recognition.training.data.disk_rows import DiskRows

        identity = hashlib.sha256()
        for row in self.rows:
            identity.update(json.dumps(row, sort_keys=True).encode() + b"\n")
        self._worker_rows = DiskRows.create(
            self.rows, dict(schema="native-worker-rows-1", rows_sha256=identity.hexdigest())
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        if "_worker_rows" in state:
            state["rows"] = state["_worker_rows"]
            state["consumer"] = copy(self.consumer)
            state["consumer"].rows = state["rows"]
            state["im_files"] = None  # Absolute final source paths are in the disk index.
        return state

    def __getitem__(self, index):
        # Carry the absolute augmentation epoch into persistent worker copies.
        epoch = getattr(self, "augmentation_epoch", 1)
        if isinstance(index, tuple):
            index, epoch = index
        bgr = self.consumer.source(index)  # Full hash/decode/dimension validation, no resize.
        bgr = resize_scene(bgr, getattr(self, "long_edge", None))
        target_h, target_w = bgr.shape[:2]
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        augmentation = None
        if getattr(self, "real_augmentation", None) is not None:
            import hashlib

            from plate_recognition.training.augmentation import augment

            seed = int(
                hashlib.sha256(
                    json.dumps([self.augmentation_seed, epoch, self.rows[index]["id"]]).encode()
                ).hexdigest()[:16],
                16,
            )
            rgb, augmentation = augment(rgb, seed, self.real_augmentation)
            augmentation.update(seed=seed, epoch=epoch)
        image = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        return dict(
            image=image,
            content_wh=(target_w, target_h),
            input_profile=(RESIZED_PROFILE if getattr(self, "long_edge", None) == 960 else PROFILE),
            row=self.rows[index],
            path=self.im_files[index] if self.im_files is not None else self.rows[index]["path"],
            real_augmentation=augmentation,
        )


def collate_native(samples):
    height = math.ceil(max(s["image"].shape[1] for s in samples) / 32) * 32
    width = math.ceil(max(s["image"].shape[2] for s in samples) / 32) * 32
    images = torch.full((len(samples), 3, height, width), 114, dtype=torch.uint8)
    boxes, points, indices, metadata = [], [], [], []
    for index, sample in enumerate(samples):
        image, row = sample["image"], sample["row"]
        h, w = image.shape[1:]
        expected_wh = sample.get("content_wh", (row["width"], row["height"]))
        if (w, h) != tuple(expected_wh):
            raise ValueError("Decoded input dimensions differ from source metadata")
        images[index, :, :h, :w] = image
        for obj in row["objects"]:
            sx, sy = w / row["width"], h / row["height"]
            x1, y1, x2, y2 = np.asarray(obj["bbox"]) * [sx, sy, sx, sy]
            boxes.append(
                [
                    (x1 + x2) / (2 * width),
                    (y1 + y2) / (2 * height),
                    (x2 - x1) / width,
                    (y2 - y1) / height,
                ]
            )
            q = np.asarray(obj["quad"], float) * [sx, sy] / [width, height]
            points.append(np.column_stack((q, np.full(4, 2.0))))
            indices.append(index)
        metadata.append(
            dict(
                id=row["id"],
                image_sha256=row["sha256"],
                source_hw=[row["height"], row["width"]],
                valid_content_hw=[h, w],
                model_input_hw=[height, width],
                scale_xy=[w / row["width"], h / row["height"]],
                input_resize=(w, h) != (row["width"], row["height"]),
                input_profile=sample.get("input_profile", PROFILE),
                padding_ltrb=[0, 0, width - w, height - h],
                objects=row["objects"],
                source_id=row.get("source_id", "fixture"),
                real_augmentation=sample.get("real_augmentation"),
            )
        )
    n = len(boxes)
    return dict(
        img=images,
        cls=torch.zeros((n, 1), dtype=torch.float32),
        bboxes=torch.tensor(boxes, dtype=torch.float32).reshape(n, 4),
        keypoints=torch.tensor(np.asarray(points), dtype=torch.float32).reshape(n, 4, 3),
        batch_idx=torch.tensor(indices, dtype=torch.long),
        im_file=[s["path"] for s in samples],
        ori_shape=[tuple(m["valid_content_hw"]) for m in metadata],
        resized_shape=[tuple(m["valid_content_hw"]) for m in metadata],
        ratio_pad=[((1.0, 1.0), (0.0, 0.0)) for _ in samples],
        native_metadata=metadata,
    )


class EpochSampler(Sampler):
    """Current CCPD subset rotation, or complete traversal for mechanism fixtures."""

    def __init__(self, dataset, seed, policy=None):
        self.dataset, self.seed, self.epoch = dataset, seed, 0
        self.rotation = None
        self.mode = "uniform"
        if policy:
            if policy.get("mode") != "ccpd_subset_rotation":
                raise ValueError("Only the current CCPD subset rotation policy is supported")
            from .ccpd_sampling import CCPDSubsetRotation

            self.rotation = CCPDSubsetRotation(dataset.rows, seed, policy)
            self.mode = "ccpd_subset_rotation"

    def indices(self):
        if self.rotation is not None:
            return self.rotation.indices(self.epoch)
        return np.random.default_rng(self.seed + self.epoch).permutation(len(self.dataset)).tolist()

    def __iter__(self):
        return iter(self.indices())

    def __len__(self):
        return len(self.rotation) if self.rotation is not None else len(self.dataset)

    def summary(self):
        result = dict(mode=self.mode, train_pool=len(self.dataset), scenes_per_epoch=len(self))
        if self.rotation is not None:
            result.update(self.rotation.summary(self.epoch))
        return result
