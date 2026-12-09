"""Immutable fixture and selected canonical plate-data training consumers."""

import hashlib
import json
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch

from plate_recognition.detection.geometry import letterbox, validate_quad
from plate_recognition.paths import transform
from plate_recognition.training.data.plates.records import validate_record


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(transform(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def _contained(root: Path, relative: str) -> Path:
    """Reject traversal, absolute paths and symlink escapes before reading assets."""
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative or ":" in relative:
        raise ValueError("Asset paths must be portable and relative")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Asset path escapes its root")
    return path


def _project_root(selection: Path) -> Path:
    for parent in selection.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "setup.py").is_file():
            return parent
    raise ValueError("Selected descriptor must be inside the project checkout")


def _canonical_meta(selection: Path, descriptor: dict) -> tuple[dict, Path]:
    if descriptor.get("contract_version") != "1.0.0":
        raise ValueError("Unsupported selected data contract")
    if descriptor.get("path_root") != "project_root":
        raise ValueError("Selected descriptor must declare project_root paths")
    root = _project_root(selection)
    canonical_path = _contained(root, descriptor["manifest"])
    supervised_path = _contained(root, descriptor["supervised_manifest"])
    asset_root = _contained(root, descriptor["asset_root"])
    canonical_hash = sha256(canonical_path)
    if canonical_hash != descriptor["manifest_sha256"]:
        raise ValueError("Selected canonical manifest SHA-256 mismatch")
    with canonical_path.open() as stream:
        original = [validate_record(json.loads(line)) for line in stream if line.strip()]
    eligible = [
        row
        for row in original
        if row["annotation_status"] == "complete"
        and all(p["quad"] is not None and all(p["corner_annotation_mask"]) for p in row["plates"])
    ]
    with supervised_path.open() as stream:
        supervised = [json.loads(line) for line in stream if line.strip()]
    # This file has no separately frozen expected hash in selected.json. Prove its
    # contents against the frozen full manifest instead of trusting a new checksum.
    if supervised != eligible:
        raise ValueError("Supervised manifest must exactly preserve eligible canonical records")
    if len(original) != descriptor["counts"]["images"]:
        raise ValueError("Selected canonical sample count mismatch")
    if len(supervised) != descriptor["supervised_images"]:
        raise ValueError("Selected supervised sample count mismatch")
    if sum(len(r["plates"]) for r in supervised) != descriptor["supervised_plate_lines"]:
        raise ValueError("Selected supervised plate count mismatch")
    # Validate leakage against the whole release, including excluded partial scenes.
    _check_membership(
        [
            {
                "id": r["sample_id"],
                "sha256": r["sha256"],
                "group": r["group_id"],
                "split": "val" if r["split"] == "validation" else r["split"],
            }
            for r in original
        ]
    )
    split_by_id = {r["sample_id"]: r["split"] for r in original}
    for row in original:
        parents = row.get("provenance", {}).get("parent_sample_ids", [])
        if parents and (
            row["split"] != "train" or any(split_by_id.get(p) != "train" for p in parents)
        ):
            raise ValueError("Synthetic parents and mosaics must remain train-only")
    samples = [
        {
            "id": r["sample_id"],
            "path": r["path"],
            "sha256": r["sha256"],
            "group": r["group_id"],
            "width": r["width"],
            "height": r["height"],
            "split": "val" if r["split"] == "validation" else r["split"],
            "source_id": r["source_id"],
            "synthetic": bool(r.get("provenance", {}).get("synthetic", False)),
            "objects": [{"bbox": p["bbox"], "quad": p["quad"]} for p in r["plates"]],
        }
        for r in supervised
    ]
    return {
        "schema": "plate-detector-canonical-v1",
        "version": descriptor["version"],
        "debug_only": False,
        "contract_version": "1.0.0",
        "corner_order": ["TL", "TR", "BR", "BL"],
        "orientation": "already_oriented",
        "coordinate_conversion": "identity: canonical half-open bbox and TL/TR/BR/BL corners",
        "source": "frozen selected public labeled data; supervised eligible subset",
        "selection": descriptor,
        "selection_sha256": sha256(selection),
        "canonical_manifest_sha256": canonical_hash,
        "supervised_manifest_sha256": sha256(supervised_path),
        "excluded_samples": len(original) - len(supervised),
        "samples": samples,
    }, asset_root


def _check_membership(samples: list[dict]) -> None:
    seen_ids, seen_hashes, seen_groups = set(), {}, {}
    for row in samples:
        sid, split = row["id"], row["split"]
        if sid in seen_ids or split not in ("train", "val", "test"):
            raise ValueError("Duplicate ID or invalid split")
        seen_ids.add(sid)
        for table, key in ((seen_hashes, row["sha256"]), (seen_groups, row["group"])):
            if key is None:  # Unknown group does not imply all such rows share a group.
                continue
            if key in table and table[key] != split:
                raise ValueError("Cross-split content/group leakage")
            table[key] = split


class PlateDataset:
    """Consume debug fixtures or selected canonical data without rewriting source records.

    Metadata and leakage checks cover all splits. Pixels are verified/decoded only when
    accessed, so constructing a training consumer never reads held-out test images.
    A positive limit selects a deterministic prefix for a bounded pilot; meta samples
    remains the complete supervised inventory for reproducibility.
    """

    def __init__(self, manifest: Path, split: str, size: int, *, limit: int | None = None):
        if split == "validation":
            split = "val"
        if split not in ("train", "val", "test"):
            raise ValueError("Invalid split")
        if size < 32 or size % 8:
            raise ValueError("Input size must be >=32 and divisible by 8")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Limit must be a positive integer")
        self.manifest = manifest.resolve()
        meta = json.loads(self.manifest.read_text())
        if meta.get("schema") == "plate-dataset-selection-1":
            self.meta, self.root = _canonical_meta(self.manifest, meta)
        elif meta.get("schema") == "plate-detector-fixture-v1":
            if meta.get("debug_only") is not True:
                raise ValueError("Fixture data must be explicitly debug-only")
            self.meta, self.root = meta, self.manifest.parent
        else:
            raise ValueError("Expected plate-detector-fixture-v1 or plate-dataset-selection-1")
        if self.meta.get("corner_order") != ["TL", "TR", "BR", "BL"]:
            raise ValueError("Dataset must explicitly declare TL/TR/BR/BL")
        if self.meta.get("orientation") != "already_oriented":
            raise ValueError("Expected already-oriented canonical images")
        self.size, self.split, self.limit = size, split, limit
        _check_membership(self.meta["samples"])
        for row in self.meta["samples"]:
            path = _contained(self.root, row["path"])
            # Retain the small historical fixture's eager validation semantics.
            if self.meta["debug_only"]:
                if sha256(path) != row["sha256"]:
                    raise ValueError(f"Invalid image hash: {row['id']}")
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (row["height"], row["width"]):
                    raise ValueError(f"Image shape/decode mismatch: {row['id']}")
            for obj in row["objects"]:
                q = validate_quad(obj["quad"])
                box = np.array(obj["bbox"], float)
                if box.shape != (4,) or not np.isfinite(box).all():
                    raise ValueError("Invalid bounding box")
                if not (
                    0 <= box[0] < box[2] <= row["width"] and 0 <= box[1] < box[3] <= row["height"]
                ):
                    raise ValueError("Empty or out-of-bounds box")
                if np.any(q < box[:2] - 1e-4) or np.any(q > box[2:] + 1e-4):
                    raise ValueError("Corners must lie inside reviewed bounding box")
        self.rows = [r for r in self.meta["samples"] if r["split"] == split]
        if limit is not None:
            self.rows = self.rows[:limit]
        if not self.rows:
            raise ValueError(f"Empty split: {split}")

    def __len__(self) -> int:
        return len(self.rows)

    def source(self, index: int) -> np.ndarray:
        row = self.rows[index]
        path = _contained(self.root, row["path"])
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Image SHA-256 mismatch: {row['id']}")
        # IMREAD_COLOR applies EXIF by default. The frozen assets already have it applied.
        image = cv2.imdecode(
            np.fromfile(path, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if image is None or image.shape[:2] != (row["height"], row["width"]):
            raise ValueError(f"Image shape/decode mismatch: {row['id']}")
        return image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        bgr, transform = letterbox(self.source(index), self.size)
        labels = []
        for obj in self.rows[index]["objects"]:
            box = transform.forward(np.asarray(obj["bbox"]).reshape(2, 2)).flatten()
            quad = transform.forward(np.asarray(obj["quad"])).flatten()
            labels.append(np.concatenate((box, quad)) / self.size)
        image = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
        return image, torch.tensor(np.array(labels).reshape(-1, 12), dtype=torch.float32)


def make_debug_fixture(destination: Path, seed: int = 123) -> Path:
    """Generate 16 synthetic scenes, with negatives and two-plate scenes; never real data."""
    destination.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(16):
        h, w = 128, 160
        image = np.clip(rng.normal(38, 6, (h, w, 3)), 0, 255).astype(np.uint8)
        objects = []
        count = 0 if index % 4 == 0 else (2 if index % 4 == 3 else 1)
        for k in range(count):
            x = int(rng.integers(12, 65))
            y = int(rng.integers(13, 35)) + k * 55
            pw, ph = int(rng.integers(60, 78)), int(rng.integers(20, 29))
            q = np.float32([[x + 2, y], [x + pw, y + 2], [x + pw - 2, y + ph], [x, y + ph - 2]])
            cv2.fillConvexPoly(image, q.astype(np.int32), (180, 65, 15))
            for gx in range(x + 8, x + pw - 5, 9):
                cv2.line(image, (gx, y + 6), (gx, y + ph - 6), (235, 235, 235), 2)
            objects.append({"bbox": [x, y, x + pw, y + ph], "quad": q.tolist()})
        path = destination / f"scene-{index:03}.png"
        if not cv2.imwrite(str(path), image):
            raise OSError("Failed to write fixture image")
        rows.append(
            {
                "id": f"synthetic-{index:03}",
                "path": path.name,
                "sha256": sha256(path),
                "group": f"synthetic-group-{index:03}",
                "width": w,
                "height": h,
                "split": "train" if index < 12 else "val",
                "objects": objects,
            }
        )
    manifest = destination / "manifest.json"
    write_json(
        manifest,
        {
            "schema": "plate-detector-fixture-v1",
            "version": "debug-v1",
            "debug_only": True,
            "seed": seed,
            "source": "procedurally generated",
            "corner_order": ["TL", "TR", "BR", "BL"],
            "orientation": "already_oriented",
            "samples": rows,
        },
    )
    return manifest
