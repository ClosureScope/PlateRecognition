"""Shared persisted evaluation records and stored-raster image loading."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def image(path, expected=None):
    # Author coordinates refer to stored pixels, without EXIF transpose.
    content = Path(path).read_bytes()
    if expected is not None and hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Source image changed: {path}")
    value = cv2.imdecode(
        np.frombuffer(content, np.uint8),
        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if value is None:
        raise ValueError(f"Unreadable original image: {path}")
    return value


def write_portable(path, value):
    """Resolve deployment paths only when reading; persist stable named references."""
    from plate_recognition.paths import transform

    write(path, transform(value))
