"""Module-owned adapters to frozen plate-record-1.0; no split or label inference."""

import copy
import re
import unicodedata
from pathlib import PurePosixPath

import numpy as np

from plate_recognition.domain.contracts import CONTRACT_VERSION, validate_box

SCHEMA_VERSION = "plate-record-1.0"


def validate_record(row):
    """Validate canonical semantics beyond the coordinator's JSON structure schema."""
    if CONTRACT_VERSION != "1.0.0" or row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported contract")
    for field in ("sample_id", "dataset_id", "dataset_version", "source_id", "path"):
        if not isinstance(row[field], str) or not row[field]:
            raise ValueError(f"missing {field}")
    rel = PurePosixPath(row["path"])
    if rel.is_absolute() or ".." in rel.parts or "\\" in row["path"] or ":" in row["path"]:
        raise ValueError("asset path must be portable and relative")
    if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
        raise ValueError("invalid SHA-256")
    w, h = row["width"], row["height"]
    if type(w) is not int or type(h) is not int or min(w, h) <= 0:
        raise ValueError("invalid dimensions")
    if row["split"] not in ("train", "validation", "test"):
        raise ValueError("noncanonical split")
    if row["orientation"] != "canonical_exif_applied":
        raise ValueError("orientation must be canonical")
    if row["group_basis"] not in ("capture", "vehicle", "duplicate_component", "unknown"):
        raise ValueError("invalid group basis")
    if row["group_id"] is not None and not isinstance(row["group_id"], str):
        raise ValueError("invalid group ID")
    if row["annotation_status"] not in ("complete", "partial", "unknown"):
        raise ValueError("invalid annotation status")
    if not isinstance(row["plates"], list):
        raise ValueError("plates must be a list")
    if not row["plates"] and (
        row["annotation_status"] != "complete" or row.get("negative_reviewed") is not True
    ):
        raise ValueError("empty plates require complete annotations and reviewed negative")
    ids = set()
    for plate in row["plates"]:
        if not plate["plate_id"] or plate["plate_id"] in ids:
            raise ValueError("invalid/duplicate plate ID")
        ids.add(plate["plate_id"])
        validate_box(tuple(plate["bbox"]), w, h)
        mask = plate["corner_annotation_mask"]
        if len(mask) != 4 or any(type(v) is not bool for v in mask):
            raise ValueError("four explicit corner annotation flags required")
        quad = plate["quad"]
        if quad is None:
            if any(mask):
                raise ValueError("annotated corners require coordinates")
        else:
            q = np.asarray(quad, dtype=float)
            if q.shape != (4, 2) or not np.isfinite(q).all():
                raise ValueError("invalid quad")
            present = q[np.array(mask)]
            if (present < 0).any() or (present[:, 0] >= w).any() or (present[:, 1] >= h).any():
                raise ValueError("annotated corner outside source frame")
            if all(mask):
                e = np.roll(q, -1, axis=0) - q
                n = np.roll(e, -1, axis=0)
                if not (e[:, 0] * n[:, 1] - e[:, 1] * n[:, 0] > 0).all():
                    raise ValueError("quad must be convex TL/TR/BR/BL")
                if q[0, 1] + q[1, 1] >= q[2, 1] + q[3, 1] or q[0, 0] + q[3, 0] >= q[1, 0] + q[2, 0]:
                    raise ValueError("semantic quad order needs review")
                x1, y1, x2, y2 = plate["bbox"]
                if (
                    (q[:, 0] < x1).any()
                    or (q[:, 0] >= x2).any()
                    or (q[:, 1] < y1).any()
                    or (q[:, 1] >= y2).any()
                ):
                    raise ValueError("box does not enclose quad")
        if plate["color"] not in (None, "unknown", "blue", "green", "yellow", "white", "black"):
            raise ValueError("invalid color")
        if plate["layout"] not in (None, "unknown", "single", "double_2_5"):
            raise ValueError("invalid layout")
        text = plate["text"]
        if text is not None and (
            not isinstance(text, str) or unicodedata.normalize("NFC", text) != text
        ):
            raise ValueError("text must be nullable NFC Unicode")
    return row


def to_canonical(row):
    """Adapt reviewed local 0.1 rows without rewriting original membership/attributes."""
    if row["schema_version"] != "plate-data-0.1":
        raise ValueError("expected local plate-data-0.1")
    if row["orientation"] != "EXIF identity":
        raise ValueError("explicit orientation transform required")
    if not row.get("reviewer") or row.get("annotation_status") not in (
        "complete",
        "partial",
        "unknown",
    ):
        raise ValueError("reviewer and explicit annotation status required")
    result = {
        "schema_version": SCHEMA_VERSION,
        "sample_id": row["image_id"],
        "dataset_id": row["source"],
        "dataset_version": row["version"],
        "path": row["path"],
        "sha256": row["sha256"],
        "width": row["width"],
        "height": row["height"],
        "source_id": row["source"],
        "group_id": row.get("component"),
        "group_basis": "duplicate_component" if row.get("component") else "unknown",
        "split": "validation" if row["split"] == "val" else row["split"],
        "annotation_status": row["annotation_status"],
        "orientation": "canonical_exif_applied",
        "negative_reviewed": row.get("negative_reviewed", False),
        "provenance": {
            "source_url": row["source_url"],
            "license": row["license"],
            "reviewer": row["reviewer"],
            "source_member": row.get("source_member"),
            "source_acquisition": row.get("source_acquisition"),
            "scene_tags": row.get("scene_tags", []),
            "review_scope": row.get("review_scope"),
            "official_split": row.get("official_split"),
            "local_split": row["split"],
            "split_basis": row.get("split_basis"),
            "source_group": row.get("group"),
            "vehicle_id": None,
            "conversion": "identity EXIF; val->validation; retain reviewed half-open bbox",
        },
        "plates": [],
    }
    ordered = sorted(
        row["plates"], key=lambda p: (p["bbox"][1], p["bbox"][0], p["bbox"][3], p["bbox"][2])
    )
    for i, plate in enumerate(ordered):
        p = copy.deepcopy(plate)
        p["plate_id"] = f"plate-{i:03d}"
        # A supplied full local quad has four annotations, not four visible corners.
        p["corner_annotation_mask"] = p.get(
            "corner_annotation_mask", [p.get("quad") is not None] * 4
        )
        result["plates"].append(p)
    return validate_record(result)


def yolo_lines(row):
    """Full-quad-only backend export; incomplete scenes must not become background."""
    validate_record(row)
    if row["annotation_status"] != "complete":
        raise ValueError("partial/unknown scene excluded from supervised YOLO export")
    w, h = row["width"], row["height"]
    lines = []
    for p in row["plates"]:
        if p["quad"] is None or not all(p["corner_annotation_mask"]):
            raise ValueError("full quad required for this pose loss; no fabricated corners")
        x1, y1, x2, y2 = p["bbox"]
        values = [0, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        for x, y in p["quad"]:
            values += [x / w, y / h, 2]
        lines.append(" ".join(f"{v:.10g}" for v in values))
    return lines
