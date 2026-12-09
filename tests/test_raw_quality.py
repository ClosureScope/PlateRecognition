"""Regression coverage for content exclusions and conservative perceptual matching."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SPEC = importlib.util.spec_from_file_location(
    "scope_quality_test", Path(__file__).parents[1] / "src/training/data/raw_scope.py"
)
scope = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scope)
quality = scope.quality_module()


@pytest.mark.parametrize(
    "text,color,expected",
    [
        ("赣AU286", "blue", "invalid-text-length"),
        ("川2CN265", "blue", "invalid-text-positions"),
        ("川A02CT6川", "blue", "invalid-text-positions"),
        ("皖AD12345", "blue", "color-text-length-mismatch"),
        ("皖A12345", "green", "color-text-length-mismatch"),
    ],
)
def test_text_rules(text, color, expected):
    assert expected in scope.reasons([dict(text=text, color=color, layout="single")])


@pytest.mark.parametrize(
    "text,color", [("京A12345", "blue"), ("京A12345", "yellow"), ("皖AD12345", "green")]
)
def test_valid_text(text, color):
    assert scope.reasons([dict(text=text, color=color, layout="single")]) == []


def test_appledouble_named_jpg_is_audited_as_nonimage_not_negative(tmp_path):
    source = tmp_path / "ccpd"
    path = source / "ccpd_np/1982.jpg"
    path.parent.mkdir(parents=True)
    payload = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X" + bytes(64)
    path.write_bytes(payload)
    rows = scope.scan({"ccpd": source})
    assert rows[0]["exclude_reasons"] == ["non-image-appledouble-resource"]
    assert rows[0]["source_dimensions"] == [None, None]
    assert path.read_bytes() == payload


@pytest.mark.parametrize(
    "q",
    [
        [[0, 0], [0, 0], [10, 5], [0, 5]],
        [[0, 0], [1, 1], [2, 2], [3, 3]],
        [[0, 0], [10, 0], [2, 1], [0, 5]],
        [[0, 0], [0.1, 0], [0.1, 0.1], [0, 0.1]],
    ],
)
def test_inbounds_invalid_geometry(q):
    assert quality.invalid_geometry(q)


def test_conflict_ignores_annotation_order_but_rejects_actual_differences():
    p = dict(
        text="京A12345", color="blue", layout="single", raw_quad=[[0, 0], [10, 0], [10, 5], [0, 5]]
    )
    rows = [dict(sha256="same", plates=[dict(p)], exclude_reasons=[]) for _ in range(3)]
    rows[1]["plates"][0]["raw_quad"] = list(reversed(p["raw_quad"]))
    quality.exclude_conflicts(rows)
    assert all(not r["exclude_reasons"] for r in rows)
    rows[2]["plates"][0]["raw_quad"] = [[0, 0], [9, 0], [10, 5], [0, 5]]
    quality.exclude_conflicts(rows)
    assert all(r["exclude_reasons"] == ["byte-copy-annotation-conflict"] for r in rows)


def test_near_duplicates_reencoded_cropped_and_unrelated_with_cache(tmp_path):
    import cv2

    rng = np.random.default_rng(2607)
    rgb = rng.integers(0, 256, (240, 400, 3), dtype=np.uint8)
    rgb = cv2.GaussianBlur(rgb, (15, 15), 4)
    cv2.rectangle(rgb, (45, 28), (170, 100), (20, 160, 240), -1)
    cv2.circle(rgb, (280, 170), 45, (240, 40, 60), -1)
    Image.fromarray(rgb).save(tmp_path / "a.png")
    Image.fromarray(rgb).save(tmp_path / "b.jpg", quality=95)
    Image.fromarray(rgb).crop((40, 24, 360, 216)).save(tmp_path / "crop.png")
    Image.fromarray(rng.integers(0, 256, rgb.shape, dtype=np.uint8)).save(
        tmp_path / "unrelated.png"
    )
    rows = [
        dict(
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            dataset="fixture",
            path=p.name,
            exclude_reasons=[],
        )
        for p in sorted(tmp_path.glob("*.*"))
    ]
    cache = tmp_path / "cache.sqlite3"
    stats = quality.near_duplicates(rows, {"fixture": tmp_path}, cache, workers=2)
    assert stats["matched_hashes"] == 3
    assert all(
        "near-duplicate-scene" in r["exclude_reasons"] for r in rows if r["path"] != "unrelated.png"
    )
    assert not next(r for r in rows if r["path"] == "unrelated.png")["exclude_reasons"]
    expected = json.dumps(rows, sort_keys=True)
    for row in rows:
        row["exclude_reasons"] = []
    quality.near_duplicates(rows, {"fixture": tmp_path}, cache, workers=1)
    assert json.dumps(rows, sort_keys=True) == expected
