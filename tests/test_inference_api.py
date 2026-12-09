"""The production API uses delivered weights and never requires training data paths."""

import json

import cv2
import numpy as np
import pytest
import torch

from plate_recognition.inference import PlateRecognizer, load_image, save_result
from plate_recognition.paths import PROJECT


@pytest.mark.usefixtures("result_weights")
def test_real_models_work_without_paths_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("PLATE_PATHS_CONFIG", str(tmp_path / "does-not-exist.json"))
    torch.set_num_threads(1)
    engine = PlateRecognizer(cache_dir=tmp_path / "cache")
    image = np.zeros((64, 128, 3), np.uint8)
    result = engine.recognize(image)
    assert result["execution"]["detector_fused"] is True
    assert result["execution"]["channels_last"] is True
    assert result["detector_input"]["input_buffer_reuse"] is True
    assert result["execution"]["tile_batch_size"] == 1
    assert result["source_dimensions"] == [128, 64]
    assert set(result["assets"]) == {"yolo", "svtr", "color"}
    assert result["ocr_input_policy"]["phase"] == "inference"
    assert isinstance(engine.reader(image), str)
    assert engine.color_reader(image) in ("blue", "green", "yellow")
    assert engine.recognize(image)["raw_detections"] == result["raw_detections"]
    with pytest.raises(InterruptedError):
        engine.recognize(image, cancelled=lambda: True)
    with pytest.raises(ValueError, match="uint8"):
        engine.recognize(image.astype(float))
    target = tmp_path / "识别.json"
    save_result(result, target)
    assert json.loads(target.read_text())["assets"] == result["assets"]
    with pytest.raises(FileExistsError):
        save_result(result, target)


def test_unicode_image_loading_and_mismatched_weights(tmp_path):
    image = np.arange(12 * 20 * 3, dtype=np.uint8).reshape(12, 20, 3)
    file = tmp_path / "车牌.png"
    file.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    np.testing.assert_array_equal(load_image(file), image)
    assets = json.loads((PROJECT / "configs/assets.json").read_text())
    invalid_checkpoint = tmp_path / "yolo.pt"
    invalid_checkpoint.write_bytes(b"invalid checkpoint")
    assets["yolo"].update(path=str(invalid_checkpoint), sha256="0" * 64)
    manifest = tmp_path / "assets.json"
    manifest.write_text(json.dumps(assets))
    with pytest.raises(ValueError, match="SHA256"):
        PlateRecognizer(assets=manifest)


@pytest.mark.usefixtures("result_weights")
def test_public_predict_command_needs_no_dataset_configuration(tmp_path):
    import subprocess
    import sys

    image = tmp_path / "scene.png"
    image.write_bytes(cv2.imencode(".png", np.zeros((64, 128, 3), np.uint8))[1].tobytes())
    output = tmp_path / "prediction.json"
    script = r"""
import os, sys, types
from pathlib import Path
root, image, output = map(Path, sys.argv[1:])
package = types.ModuleType("plate_recognition")
package.__path__ = [str(root / "src")]
sys.modules["plate_recognition"] = package
os.environ["PLATE_PATHS_CONFIG"] = str(output.parent / "missing-paths.json")
os.environ["XDG_CACHE_HOME"] = str(output.parent / "cache")
os.environ["LOCALAPPDATA"] = str(output.parent / "cache")
from plate_recognition.__main__ import main
sys.argv = ["plate-recognition", "predict", "--help"]
try:
    main()
except SystemExit as error:
    assert error.code == 0
sys.argv = ["plate-recognition", "predict", "--image", str(image), "--output", str(output),
            "--threads", "1", "--yolo", str(root / "models/weights/yolo.pt")]
assert main() == 0
assert not any(name.startswith(("plate_recognition.training", "plate_recognition.evaluation"))
               for name in sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", script, str(PROJECT), str(image), str(output)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(output.read_text())
    assert set(result) == {
        "execution",
        "detector_input",
        "raw_detections",
        "predictions",
        "failures",
        "ocr_input_policy",
        "color_input_policy",
    }
    assert result["execution"]["channels_last"] is True
    assert result["execution"]["detector_fused"] is True
