"""Predicted boundary plates remain usable while GT/source admission stays strict."""

from types import SimpleNamespace

import numpy as np
import pytest

from plate_recognition.evaluation import scene
from plate_recognition.pipeline.runtime import native_crop, recognize_scene
from plate_recognition.preprocessing.native_geometry import crop_geometry
from plate_recognition.preprocessing.predicted_crop import POLICY, predicted_crop


def quad(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_border_padding_keeps_source_pixels_and_original_corners():
    rgb = np.arange(10 * 20 * 3, dtype=np.uint8).reshape(10, 20, 3)
    points = np.array(quad(-2, 0, 19, 9), dtype=float)
    before = points.copy()
    crop, meta = predicted_crop(rgb, points)
    np.testing.assert_array_equal(points, before)
    np.testing.assert_array_equal(meta["ordered_quad"], points)
    assert crop.shape == (10, 22, 3)
    np.testing.assert_array_equal(crop[:, 2:], rgb)
    np.testing.assert_array_equal(crop[:, :2], np.repeat(rgb[:, :1], 2, axis=1))
    assert meta["out_of_bounds"] is True
    assert meta["outside_ltrb"] == [2, 0, 0, 0]
    assert meta["valid_fraction"] == pytest.approx(20 / 22)
    assert meta["valid_pixels"] == 200
    assert meta["valid_bounds_xyxy"] == [2, 0, 22, 10]
    with pytest.raises(ValueError, match="out of image bounds"):
        crop_geometry(points, 20, 10)
    with pytest.raises(ValueError, match="out of image bounds"):
        native_crop(rgb, points)


@pytest.mark.parametrize(
    "points",
    [
        quad(-0.01, 1, 18, 8),
        quad(1, -2, 18, 8),
        quad(1, 1, 21, 8),
        quad(1, 1, 18, 12),
        quad(-2, -2, 21, 12),
    ],
)
def test_all_source_edges_and_fractional_overflow_can_be_recognized(points):
    crop, meta = predicted_crop(np.zeros((10, 20, 3), np.uint8), points)
    assert meta["out_of_bounds"]
    assert 0 < meta["valid_fraction"] <= 1
    assert meta["dimensions"] == [crop.shape[1], crop.shape[0]]
    assert meta["prediction_crop_policy"] == POLICY["name"]


@pytest.mark.parametrize(
    "points,message",
    [
        (quad(-20, 0, -10, 9), "no visible source area"),
        (quad(-100000, 0, 10, 9), "allocation limits"),
        ([[float("nan"), 0], [19, 0], [19, 9], [0, 9]], "finite"),
        ([[-1, 0], [0, 0], [1, 0], [2, 0]], "degenerate"),
    ],
)
def test_invalid_predictions_are_isolated_instead_of_allocating_bad_crops(points, message):
    with pytest.raises(ValueError, match=message):
        predicted_crop(np.zeros((10, 20, 3), np.uint8), points)


def test_scene_keeps_boundary_plate_and_independent_color_when_ocr_fails():
    predictions = [
        dict(score=0.9, quad=quad(-2, 0, 19, 9)),
        dict(score=0.8, quad=quad(-20, 0, -10, 9)),
        dict(score=0.7, quad=quad(1, 1, 18, 8)),
    ]
    seen = []

    def read(crop):
        seen.append(crop.shape)
        if len(seen) == 1:
            raise ValueError("fixture OCR failure")
        return "fixture"

    color = SimpleNamespace(predict=lambda crop: dict(color="blue"))
    raw, outputs, failures = recognize_scene(
        np.zeros((10, 20, 3), np.uint8), lambda image: predictions, read, color
    )
    assert raw is predictions
    assert len(outputs) == 2 and len(failures) == 2
    assert outputs[0]["quad"] == predictions[0]["quad"]
    assert outputs[0]["text"] == "" and outputs[0]["color"] == "blue"
    assert outputs[0]["crop_geometry"]["out_of_bounds"]
    assert outputs[1]["text"] == "fixture"


def test_evaluation_uses_tolerant_prediction_crop_and_strict_gt(tmp_path, monkeypatch):
    points = quad(-2, 0, 19, 9)
    monkeypatch.setattr(scene, "image", lambda *args: np.zeros((10, 20, 3), np.uint8))
    row = dict(
        id="fixture",
        sha256="fixture",
        dataset="fixture",
        path="image.jpg",
        plates=[dict(text="京A12345", color="blue", quad=points)],
    )
    record = scene.evaluate_scene(
        row,
        {"fixture": tmp_path},
        lambda image: [dict(score=0.9, quad=points)],
        lambda crop: "京A12345",
    )
    assert record["predictions"][0]["text"] == "京A12345"
    assert record["predictions"][0]["crop_geometry"]["out_of_bounds"]
    assert "out of image bounds" in record["gt_crops"][0]["error"]
