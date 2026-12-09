"""Shared hash and JSON helpers for reproducible data preparation."""

import hashlib
import json
from pathlib import Path

from plate_recognition.paths import transform

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write(path, value):
    Path(path).write_text(
        json.dumps(transform(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
