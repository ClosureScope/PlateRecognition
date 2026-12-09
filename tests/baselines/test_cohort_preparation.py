"""Recreated TEST crops preserve author geometry, labels, and source hashes."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def test_build_native_multi_plate_and_negative_rows(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/evaluation/baseline_support"))
    spec = importlib.util.spec_from_file_location(
        "baseline_cohort_preparation", ROOT / "scripts/evaluation/baseline_support/cohort.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    originals = tmp_path / "photos"
    originals.mkdir()
    Image.fromarray(np.arange(80 * 120 * 3, dtype=np.uint8).reshape(80, 120, 3)).save(
        originals / "scene.png"
    )
    row = dict(
        id="scene",
        dataset="ccpd",
        path="scene.png",
        source_dimensions=[120, 80],
        sha256=module.sha(originals / "scene.png"),
        plates=[
            dict(text="京A12345", color="blue", quad=[[10, 10], [50, 10], [50, 30], [10, 30]]),
            dict(text="京B12345", color="yellow", quad=[[60, 40], [110, 40], [110, 70], [60, 70]]),
        ],
    )
    crops = tmp_path / "another-disk/crops"
    result = module.build_row(row, {"ccpd": originals}, crops)
    assert result["path"] == "dataset:ccpd/scene.png"
    assert [t["crop_dimensions"] for t in result["truth"]] == [[41, 21], [51, 31]]
    assert [t["text"] for t in result["truth"]] == [p["text"] for p in row["plates"]]
    assert module.build_row(row, {"ccpd": originals}, crops) == result
    assert module.build_row(dict(row, plates=[]), {"ccpd": originals}, crops)["truth"] == []
    crop = crops / Path(result["truth"][0]["crop_path"]).name
    Image.new("RGB", (41, 21)).save(crop)
    with pytest.raises(ValueError, match="Existing crop differs"):
        module.build_row(row, {"ccpd": originals}, crops)
    with pytest.raises(ValueError, match="escapes"):
        module.build_row(dict(row, path="../scene.png"), {"ccpd": originals}, crops)
