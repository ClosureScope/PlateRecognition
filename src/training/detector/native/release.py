"""Adapt the NEW pinned raw split to native detection; never reuse historical selections."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from plate_recognition.detection.geometry import validate_quad
from plate_recognition.paths import read_json, transform
from plate_recognition.training.data.split_raw import (
    ALGORITHM,
    FILTER_POLICY,
    audit,
    digest,
    file_sha,
    read_rows,
    verify,
)

SCHEMA = "final-native-detector-release-1"


def load_release(selected):
    selected = Path(selected).resolve()
    meta = read_json(selected)
    if meta.get("schema") != SCHEMA:
        raise ValueError("Expected new final native detector release")
    split_dir = Path(meta["split_dir"])
    if file_sha(split_dir / "manifest.json") != meta["split_manifest_sha256"]:
        raise ValueError("Pinned split manifest changed")
    split_meta = json.loads((split_dir / "manifest.json").read_text())
    if split_meta["algorithm"] != ALGORITHM or split_meta.get("filter_policy") != FILTER_POLICY:
        raise ValueError("Detector requires the current single-row split")
    originals = read_rows(split_dir / "all.jsonl")
    if digest(originals) != split_meta["records_sha256"]:
        raise ValueError("Pinned split membership changed")
    audit(originals)
    for split in ("train", "val", "test"):
        if read_rows(split_dir / f"{split}.jsonl") != [r for r in originals if r["split"] == split]:
            raise ValueError("Split file changed: " + split)
    samples = read_rows(selected.parent / "samples.jsonl")
    if digest(samples) != meta["samples_sha256"]:
        raise ValueError("Detector samples changed")
    expected = {r["id"]: r for r in originals if r["split"] != "test"}
    if len(samples) != len(expected) or {r["id"] for r in samples} != set(expected):
        raise ValueError("Detector must retain every TRAIN/VAL scene and no TEST scene")
    for row in samples:
        original = expected[row["id"]]
        if len(row["objects"]) != len(original["plates"]):
            raise ValueError("Detector target count differs from the shared source split")
        if any(row[k] != original[k] for k in ("sha256", "split")):
            raise ValueError("Detector source identity/split changed")
    return meta, transform(samples, expand=True)


def audit_raw_release(selected):
    meta, rows = load_release(selected)
    return dict(
        selection_sha256=file_sha(Path(selected)),
        version=SCHEMA,
        split_manifest_sha256=meta["split_manifest_sha256"],
        samples_sha256=meta["samples_sha256"],
        split_counts={s: sum(r["split"] == s for r in rows) for s in ("train", "val")},
        grouping="new split: exact-image hashes and known plate identity components",
        debug=False,
        test_pixels="NOT READ; TEST metadata only",
    )


def prepare_release(split_dir, roots, output, expected_split_sha256):
    """Verify source hashes, read TRAIN/VAL headers, preserve all annotated scene targets."""
    split_dir, output = Path(split_dir).resolve(), Path(output).resolve()
    roots = {k: Path(v).resolve() for k, v in roots.items()}
    if set(roots) != {"ccpd", "ccpd-green", "crpd"}:
        raise ValueError("All three fresh raw families are required")
    # This verifies original bytes for all splits, but never decodes TEST images.
    verify(split_dir, roots, expected_split_sha256)
    originals = read_rows(split_dir / "all.jsonl")
    samples = []
    for row in originals:
        if row["split"] == "test":
            continue
        if row.get("annotation_status") == "partial":
            raise ValueError(f"Partial scene needs explicit annotation admission: {row['id']}")
        path = (roots[row["dataset"]] / row["path"]).resolve()
        if not path.is_relative_to(roots[row["dataset"]]):
            raise ValueError("Escaping original source")
        with Image.open(path) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"Nonidentity EXIF needs explicit admission: {row['id']}")
            width, height = image.size
        objects = []
        for plate in row["plates"]:
            q = np.asarray(plate.get("quad", plate.get("raw_quad")), dtype=float)
            if q.shape != (4, 2) or not np.isfinite(q).all():
                raise ValueError(f"Invalid original quad: {row['id']}")
            # Deterministic geometric ordering; original coordinates remain unmodified.
            center = q.mean(axis=0)
            q = q[np.argsort(np.arctan2(q[:, 1] - center[1], q[:, 0] - center[0]))]
            q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
            validate_quad(q)
            if (q < 0).any() or (q[:, 0] >= width).any() or (q[:, 1] >= height).any():
                raise ValueError(f"Original corner out of bounds: {row['id']}")
            if q[0, 1] + q[1, 1] >= q[2, 1] + q[3, 1] or (q[0, 0] + q[3, 0] >= q[1, 0] + q[2, 0]):
                raise ValueError(f"Ambiguous corner ordering: {row['id']}")
            objects.append(
                dict(
                    quad=q.tolist(),
                    bbox=[
                        float(q[:, 0].min()),
                        float(q[:, 1].min()),
                        min(width, float(q[:, 0].max()) + 1),
                        min(height, float(q[:, 1].max()) + 1),
                    ],
                    color=plate["color"],
                    layout=plate["layout"],
                )
            )
        samples.append(
            dict(
                id=row["id"],
                path=str(path),
                sha256=row["sha256"],
                split=row["split"],
                width=width,
                height=height,
                source_id=row["dataset"],
                group=row["group_id"],
                objects=objects,
                label_path=row["label_path"],
                label_sha256=row["label_sha256"],
            )
        )
    output.mkdir(parents=True, exist_ok=False)
    samples = transform(samples)
    (output / "samples.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in samples), encoding="utf-8"
    )
    meta = dict(
        schema=SCHEMA,
        split_dir=str(split_dir),
        split_manifest_sha256=expected_split_sha256,
        samples_sha256=digest(samples),
        roots={k: str(v) for k, v in roots.items()},
        input_resize=False,
        old_manual_exclusions=False,
        test_pixels="NOT DECODED; source bytes hashed for split verification only",
        geometry="source coordinates; angle ordering TL/TR/BR/BL; enclosing half-open bbox",
    )
    (output / "selected.json").write_text(json.dumps(transform(meta), indent=2) + "\n")
    return output / "selected.json"


class SceneConsumer:
    def __init__(self, selected, split, limit=None):
        self.meta, rows = load_release(selected)
        self.rows = [r for r in rows if r["split"] == ("val" if split == "validation" else split)]
        if limit is not None:
            if type(limit) is not int or limit < 1:
                raise ValueError("Limit must be positive")
            self.rows = self.rows[:limit]
        if not self.rows or split == "test":
            raise ValueError("Only nonempty TRAIN/VAL may be consumed")
        self.root = Path("/")

    def source(self, index):
        row = self.rows[index]
        path = Path(row["path"])
        family_root = Path(self.meta["roots"][row["source_id"]]).resolve()
        if not path.resolve().is_relative_to(family_root):
            raise ValueError("Raw source path escaped: " + row["id"])
        encoded = path.read_bytes()
        if hashlib.sha256(encoded).hexdigest() != row["sha256"]:
            raise ValueError("Raw source identity changed: " + row["id"])
        image = cv2.imdecode(
            np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if image is None or image.shape[:2] != (row["height"], row["width"]):
            raise ValueError("Raw image dimensions changed: " + row["id"])
        return image
