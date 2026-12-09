"""Delivered result checkpoints load without recovery state or training modules."""

import json

import numpy as np
import pytest
import torch

from plate_recognition.paths import PROJECT
from plate_recognition.pipeline.runtime import NativeDetector, SVTRReader
from plate_recognition.recognition.color.runtime import ColorReader


@pytest.mark.parametrize(
    "name,reader", [("yolo", NativeDetector), ("svtr", SVTRReader), ("color", ColorReader)]
)
def test_result_checkpoint_and_inference(name, reader, result_weights, tmp_path):
    assets = json.loads((PROJECT / "configs/assets.json").read_text())
    path = result_weights[name]
    options = {"cache_dir": tmp_path / "cache"} if name == "yolo" else {}
    model = reader(path, device="cpu", **options)
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["schema"] == "plate-inference-result-1"
    assert state["selected_epoch"] == assets[name]["selected_epoch"]
    assert state["source_checkpoint_sha256"] == assets[name]["source_checkpoint_sha256"]
    assert state["resumable"] is False
    assert not {"optimizer", "raw_model_state", "rng", "sampling_state"} & state.keys()
    result = model(np.zeros((43, 128, 3), np.uint8))
    assert isinstance(result, list if name == "yolo" else str)
