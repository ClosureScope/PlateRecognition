"""Validate the single current TEST result and its current source identity."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_identity(root=ROOT):
    directories = ("detection", "preprocessing", "recognition", "pipeline", "evaluation")
    paths = [p for name in directories for p in (root / "src" / name).rglob("*.py")]
    paths = [p for p in paths if p.name != "current.py"]
    paths += [root / "src/inference.py", root / "src/predict.py", root / "src/paths.py"]
    paths += [
        root / "configs" / name
        for name in ("assets.json", "detector-input-policy.json", "ocr-input-policy.json")
    ]
    return {str(p.relative_to(root)): sha(p) for p in sorted(paths)}


def validate_current(root=ROOT):
    pointer = json.loads((root / "configs/evaluation/latest.json").read_text())
    path = root / pointer["metrics"]
    if pointer["state"] != "current" or sha(path) != pointer["metrics_sha256"]:
        raise ValueError("Current TEST metrics are missing, pending or changed")
    metrics = json.loads(path.read_text())
    if metrics["version"] != pointer["version"] or metrics["state"] != "completed":
        raise ValueError("Current TEST version is not completed")
    if metrics["current_source_sha256"] != source_identity(root):
        raise ValueError("TEST metrics are stale: inference/scoring source or config changed")
    return metrics
