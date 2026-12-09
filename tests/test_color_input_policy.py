"""Color and OCR use the same bounds, with Color-specific stride8 padding."""

import math

import numpy as np
import pytest
import torch

from plate_recognition.preprocessing.ocr_scale import load_policy, prepare_ocr_input
from plate_recognition.recognition.color.runtime import ColorReader


class ObservedColorModel:
    def __call__(self, images, sizes):
        self.images, self.sizes = images.clone(), sizes.clone()
        return torch.tensor([[1.0, 2.0, 3.0]])


def reader(phase):
    instance = ColorReader.__new__(ColorReader)
    instance.input_policy = load_policy(phase)
    instance.device = torch.device("cpu")
    instance.classes = ("blue", "green", "yellow")
    instance.model = ObservedColorModel()
    return instance


@pytest.mark.parametrize("phase", ["train", "val", "test", "inference"])
@pytest.mark.parametrize("height", [20, 43, 80, 113, 114, 200])
def test_actual_color_input_pixels_dimensions_and_phase(phase, height):
    rgb = np.random.default_rng(height).integers(0, 256, (height, 173, 3), dtype=np.uint8)
    color = reader(phase)
    expected, scale = prepare_ocr_input(rgb, load_policy(phase))
    result = color.predict(rgb)
    metadata = result["color_input"]
    width, target_height = expected.shape[1], expected.shape[0]
    assert metadata["source_crop_dimensions"] == [173, height]
    assert metadata["crop_dimensions"] == [173, height]
    assert metadata["valid_content_dimensions"] == [width, target_height]
    assert metadata["model_input_dimensions"] == [
        math.ceil(width / 8) * 8,
        math.ceil(target_height / 8) * 8,
    ]
    assert metadata["phase"] == phase and metadata["action"] == scale["action"]
    assert metadata["input_resize"] == metadata["resampled"] == scale["resampled"]
    assert color.model.sizes.tolist() == [[width, target_height]]
    restored = ((color.model.images[0, :, :target_height, :width] + 1) * 127.5).round().byte()
    np.testing.assert_array_equal(restored.permute(1, 2, 0).numpy(), expected)
    assert result["color"] == "yellow"
