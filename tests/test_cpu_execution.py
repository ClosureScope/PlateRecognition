"""CPU batch1 preparation preserves image tensors and reuses bounded storage."""

import math

import numpy as np
import pytest
import torch

from plate_recognition.detection.cpu_execution import CPUPredictor
from plate_recognition.detection.resolution import resize_scene


def expected_input_tensor(bgr):
    image = resize_scene(bgr, 960)
    h, w = image.shape[:2]
    padded = np.full((math.ceil(h / 32) * 32, math.ceil(w / 32) * 32, 3), 114, np.uint8)
    padded[:h, :w] = image[..., ::-1]
    return torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).float() / 255


@pytest.mark.parametrize("width,height", [(120, 80), (960, 720), (1920, 1080)])
def test_prepared_tensor_is_bitwise_identical_and_buffer_is_reused(width, height):
    rgb = np.random.default_rng(2607).integers(0, 256, (height, width, 3), dtype=np.uint8)
    before = rgb.copy()
    runner = CPUPredictor(None, None)
    first, _ = runner.prepare(rgb)
    expected = expected_input_tensor(rgb).unsqueeze(0)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    address = first.data_ptr()
    second, _ = runner.prepare(rgb)
    assert second.data_ptr() == address
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    np.testing.assert_array_equal(rgb, before)


def test_larger_batches_are_rejected():
    runner = CPUPredictor(None, None)
    with pytest.raises(ValueError, match="batch1"):
        runner.prepare([np.zeros((400, 960, 3), np.uint8)] * 2)


def test_desktop_uses_shared_defaults(monkeypatch):
    from plate_recognition import inference

    engine = object()
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return engine

    monkeypatch.setattr(inference, "PlateRecognizer", factory)
    assert inference.create_desktop_recognizer() is engine
    assert calls == [{}]


@pytest.mark.parametrize("cores,expected", [(None, 1), (1, 1), (8, 4), (32, 8)])
def test_shared_thread_policy(monkeypatch, cores, expected):
    from plate_recognition.detection import cpu_execution

    monkeypatch.setattr(cpu_execution.os, "cpu_count", lambda: cores)
    calls = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    assert cpu_execution.configure_threads() == expected
    assert cpu_execution.configure_threads("cuda") == 1
    assert cpu_execution.configure_threads("cpu", 3) == 3
    assert calls == [expected, 1, 3]
    with pytest.raises(ValueError, match="threads"):
        cpu_execution.configure_threads("cpu", 0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_detector_defaults_apply_cpu_optimization_after_fusion(monkeypatch, device):
    from types import SimpleNamespace

    from ultralytics.models.yolo import pose

    from plate_recognition.pipeline import runtime

    calls = []

    class Model:
        stride = torch.tensor([4, 8, 16, 32])
        model = [SimpleNamespace(nc=1, kpt_shape=[4, 3])]

        def float(self):
            return self

        def to(self, *args, **kwargs):
            return self

        def eval(self):
            return self

        def fuse(self, **kwargs):
            calls.append("fuse")

    monkeypatch.setattr(
        runtime, "load_library", lambda cache: lambda *a, **k: SimpleNamespace(model=Model())
    )
    monkeypatch.setattr(runtime, "apply_precision", lambda *a: None)
    monkeypatch.setattr(runtime, "configure_threads", lambda *a: 4)
    monkeypatch.setattr(pose, "PoseValidator", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr(
        runtime.NativeDetector, "_initialize_cpu_executor", lambda self: calls.append("cpu")
    )
    # Use a stand-in for PoseModel so FP32's checkpoint-class reset stays local.
    import ultralytics.nn.tasks as tasks

    monkeypatch.setattr(tasks, "PoseModel", Model)
    detector = runtime.NativeDetector("unused.pt", device)
    if device == "cpu":
        assert calls == ["fuse", "cpu"]
        assert detector.execution == dict(
            cpu_threads=4,
            detector_fused=True,
            tile_batch_size=1,
            input_buffer_reuse=True,
            channels_last=True,
        )
    else:
        assert calls == []
        assert detector.execution["detector_fused"] is False


def test_predict_cli_uses_shared_cpu_defaults_without_dataset_paths(tmp_path, monkeypatch):
    import json
    import sys

    from plate_recognition import predict

    calls = []
    execution = dict(detector_fused=True, channels_last=True, input_buffer_reuse=True)

    class Recognizer:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def recognize_file(self, path):
            return dict(
                execution=execution,
                detector_input={},
                raw_detections=[],
                predictions=[],
                failures=[],
                ocr_input_policy={},
                color_input_policy={},
            )

    monkeypatch.setattr(predict, "PlateRecognizer", Recognizer)
    monkeypatch.setenv("PLATE_PATHS_CONFIG", str(tmp_path / "missing.json"))
    output = tmp_path / "prediction.json"
    monkeypatch.setattr(sys, "argv", ["predict", "--image", "stub.png", "--output", str(output)])
    predict.main()
    assert calls == [dict(device="cpu", precision="fp32", threads=None, assets=None)]
    assert json.loads(output.read_text())["execution"] == execution


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("override,expected", [([], "cuda"), (["--device", "cpu"], "cpu")])
def test_batch_evaluation_defaults_to_gpu(tmp_path, monkeypatch, split, override, expected):
    import sys
    from pathlib import Path

    from plate_recognition.evaluation import runner

    calls = []
    monkeypatch.setattr(runner, "location", lambda name: tmp_path / name)
    monkeypatch.setattr(runner, "split_directory", lambda: tmp_path)
    monkeypatch.setattr(runner, "resolve", Path)
    monkeypatch.setattr(runner, "run", calls.append)
    monkeypatch.setattr(torch, "set_num_threads", lambda threads: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plate-recognition",
            "evaluate",
            "--split",
            split,
            "--split-sha256",
            "stub",
            "--output",
            str(tmp_path),
            *override,
        ],
    )
    runner.main()
    assert calls[0].device == expected


def test_independent_color_evaluation_defaults_to_gpu(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from plate_recognition.evaluation import color

    calls = []
    monkeypatch.setattr(color, "location", lambda name: tmp_path / name)
    monkeypatch.setattr(color, "resolve", Path)
    monkeypatch.setattr(color, "run", calls.append)
    monkeypatch.setattr(
        sys, "argv", ["color", "evaluate", "--split-sha256", "stub", "--output", str(tmp_path)]
    )
    color.main()
    assert calls[0].device == "cuda"
