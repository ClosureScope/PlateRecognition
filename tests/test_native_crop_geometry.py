"""Filtered source corners remain unchanged throughout native crop geometry."""

import numpy as np
import pytest

from plate_recognition.preprocessing.plate_rectification import rectify
from plate_recognition.training.data.native_geometry import crop_geometry


def test_native_warp_uses_original_fractional_corners_and_pixel_boundaries():
    points = np.array([[19, 11], [0, 11], [0.25, 0], [19, 0.5]])
    before = points.copy()
    geometry = crop_geometry(points, 20, 12)
    assert np.array_equal(points, before)
    assert sorted(map(tuple, geometry["ordered_quad"])) == sorted(map(tuple, points))
    crop, matrix = rectify(np.zeros((12, 20, 3), dtype=np.uint8), geometry["ordered_quad"])
    assert list(crop.size) == geometry["dimensions"]
    assert matrix is not None
    assert not {"corners_clamped", "clamped_source_quad", "fallback_box"} & geometry.keys()


@pytest.mark.parametrize("point", [(-0.01, 0), (0, -1), (19.01, 0), (0, 11.01)])
def test_stale_outside_corners_fail_instead_of_being_projected(point):
    points = np.array([point, [19, 0], [19, 11], [0, 11]])
    before = points.copy()
    with pytest.raises(ValueError, match="out of image bounds"):
        crop_geometry(points, 20, 12)
    assert np.array_equal(points, before)


def test_degenerate_geometry_fails_instead_of_bounding_pixel_fallback():
    with pytest.raises(ValueError, match="degenerate"):
        crop_geometry([[0, 0], [1, 0], [2, 0], [3, 0]], 20, 12)
