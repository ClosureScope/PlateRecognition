"""Read hash-pinned third-party glyph images without copying their generator code."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .synthetic import LETTERS, PROVINCES, sha

ATLAS_SPECIALS = "警学挂使领港澳"


@lru_cache(maxsize=8)
def atlas_index(path, expected_sha=None):
    payload = Path(path).read_bytes()
    if expected_sha and hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError("Atlas index hash mismatch")
    data = json.loads(payload)
    return {r["path"]: r for r in data["files"]}


def glyph_record(font, character):
    family = font.get("atlas_family")
    if (
        family not in {"140", "green"}
        or character not in PROVINCES + LETTERS + "0123456789" + ATLAS_SPECIALS
    ):
        raise ValueError("Unsupported atlas family or glyph")
    relative = f"font_model/{family}_{character}.jpg"
    return atlas_index(font["path"], font.get("sha256"))[relative]


@lru_cache(maxsize=256)
def checked_mask(path, expected_sha):
    if sha(path) != expected_sha:
        raise ValueError("Atlas glyph hash mismatch: " + str(path))
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    if not (gray < 128).any() or (gray < 128).all():
        raise ValueError("Blank or invalid glyph template")
    alpha = 255 - gray
    alpha[alpha < 16] = 0
    return Image.fromarray(alpha)


def validate_atlas(font):
    for key in ("source", "license", "license_path"):
        if not font.get(key):
            raise ValueError("Atlas source and license required")
    Path(font["license_path"]).read_bytes()
    index = atlas_index(font["path"], font.get("sha256"))
    for family in ("140", "green"):
        specials = ATLAS_SPECIALS if family == "140" else ""
        for char in PROVINCES + LETTERS + "0123456789" + specials:
            record = index[f"font_model/{family}_{char}.jpg"]
            path = Path(font["path"]).parent / record["path"]
            if sha(path) != record["sha256"]:
                raise ValueError("Atlas asset changed")
            mask = checked_mask(str(path), record["sha256"])
            if mask.size != (record["width"], record["height"]):
                raise ValueError("Atlas dimensions mismatch")
