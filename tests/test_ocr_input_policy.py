"""Phase separation, interpolation, boundaries and actual reader metadata contracts."""

import json

import cv2
import numpy as np
import pytest
import torch

from plate_recognition.pipeline.runtime import SVTRReader, recognize_crop, recognize_scene
from plate_recognition.preprocessing.ocr_scale import load_policy, prepare_ocr_input


@pytest.mark.parametrize("phase", ["train", "val", "validation"])
@pytest.mark.parametrize("height", [15, 42, 43, 80, 113, 114, 132, 133, 134, 320])
def test_native_phases_preserve_original_array_and_pixels(phase, height):
    image = np.random.default_rng(height).integers(0, 256, (height, 173, 3), dtype=np.uint8)
    output, metadata = prepare_ocr_input(image, load_policy(phase))
    assert output is image
    assert not metadata["resampled"] and metadata["interpolation"] is None
    assert metadata["source_crop_dimensions"] == metadata["valid_content_dimensions"]


@pytest.mark.parametrize("phase", ["test", "inference"])
@pytest.mark.parametrize("height", [43, 44, 80, 112, 113])
def test_inclusive_bounds_are_exact_no_ops(phase, height):
    image = np.zeros((height, 200, 3), np.uint8)
    result, info = prepare_ocr_input(image, load_policy(phase))
    assert result is image and info["action"] == "none"


def test_resize_policy_preserves_aspect_ratio_and_selects_correct_interpolation():
    small = np.random.default_rng(1).integers(0, 256, (20, 80, 3), dtype=np.uint8)
    large = np.random.default_rng(2).integers(0, 256, (200, 601, 3), dtype=np.uint8)
    policy = load_policy("test")
    up, info = prepare_ocr_input(small, policy)
    assert up.shape == (43, 172, 3)
    assert np.array_equal(up, cv2.resize(small, (172, 43), interpolation=cv2.INTER_CUBIC))
    assert info["source_crop_dimensions"] == [80, 20] and info["action"] == "upsample"
    down, info = prepare_ocr_input(large, policy)
    assert down.shape == (113, 340, 3)
    assert np.array_equal(down, cv2.resize(large, (340, 113), interpolation=cv2.INTER_AREA))
    assert info["source_crop_dimensions"] == [601, 200] and info["action"] == "downsample"


def test_invalid_phase_and_config_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        load_policy("typo-test")
    from plate_recognition.preprocessing.ocr_scale import DEFAULT_CONFIG

    config = json.loads(DEFAULT_CONFIG.read_text())
    config["rescale_phases"].append("val")
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="TRAIN/VAL"):
        load_policy("test", path)


class ObservedModel:
    def __call__(self, images, sizes):
        self.images, self.sizes = images.clone(), sizes.clone()
        logits = torch.zeros(3, 1, 2)
        logits[:, :, 1] = 1
        return logits, torch.tensor([3])


def fixture_reader(phase):
    reader = SVTRReader.__new__(SVTRReader)
    reader.input_policy = load_policy(phase)
    reader.device, reader.vocabulary = torch.device("cpu"), ["A"]
    reader.model = ObservedModel()
    return reader


@pytest.mark.parametrize(
    "phase,content_height,padded_height",
    [
        ("val", 20, 64),
        ("test", 43, 64),
        ("inference", 43, 64),
    ],
)
def test_reader_applies_policy_before_padding_and_records_both_dimensions(
    phase, content_height, padded_height
):
    reader = fixture_reader(phase)
    rgb = np.full((20, 80, 3), 127, np.uint8)
    result = recognize_crop(reader, rgb)
    assert result["text"] == "A"
    metadata = result["ocr_input"]
    assert metadata["source_crop_dimensions"] == [80, 20]
    assert metadata["valid_content_dimensions"][1] == content_height
    assert metadata["model_input_dimensions"][1] == padded_height
    assert reader.model.sizes.tolist()[0][1] == content_height
    assert reader(rgb) == result["text"]


def test_scene_rectification_stays_native_ocr_input_is_scaled():
    quad = [[5, 5], [84, 5], [84, 24], [5, 24]]

    def detector(image):
        return [dict(quad=quad, score=0.9, bbox=[5, 5, 85, 25])]

    raw, outputs, failures = recognize_scene(
        np.zeros((30, 90, 3), np.uint8), detector, fixture_reader("inference")
    )
    assert not failures and raw[0]["quad"] == outputs[0]["quad"] == quad
    assert outputs[0]["crop_geometry"]["dimensions"] == [80, 20]
    assert outputs[0]["ocr_input"]["valid_content_dimensions"] == [172, 43]


def test_final_bounds_are_training_p10_p90():
    policy = load_policy("test")
    assert (policy["lower_height"], policy["upper_height"]) == (43, 113)
    assert policy["lower_height"] == policy["basis"]["height_percentiles"]["p10"]
    assert policy["upper_height"] == policy["basis"]["height_percentiles"]["p90"]
    for phase in ("test", "inference"):
        original = np.zeros((114, 200, 3), np.uint8)
        resized, metadata = prepare_ocr_input(original, load_policy(phase))
        assert resized.shape == (113, 199, 3)
        assert metadata["action"] == "downsample"
