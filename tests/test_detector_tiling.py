"""Native tile coverage, exact coordinate mapping, global dedup and VAL isolation."""

import numpy as np
import pytest

from plate_recognition.detection.tiling import detect, load_policy, starts, windows


def prediction(box, score=0.9):
    x0, y0, x1, y1 = box
    return dict(bbox=list(box), quad=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], score=score)


@pytest.mark.parametrize("width,height", [(961, 100), (100, 2000), (4096, 3072), (961, 961)])
def test_full_original_coverage_with_bounded_native_tiles(width, height):
    coverage = np.zeros((height, width), np.uint8)
    for x0, y0, x1, y1 in windows(width, height, 960, 256):
        assert 0 < x1 - x0 <= 960 and 0 < y1 - y0 <= 960
        coverage[y0:y1, x0:x1] += 1
    assert coverage.min() >= 1
    for length in (width, height):
        offsets = starts(length, 960, 256)
        assert offsets[0] == 0 and offsets[-1] == max(0, length - 960)
        assert all(b - a <= 704 for a, b in zip(offsets, offsets[1:], strict=False))


@pytest.mark.parametrize("phase", ["train", "val", "validation"])
def test_train_val_never_tile(phase):
    image = np.zeros((1400, 1800, 3), np.uint8)
    calls = []
    expected = [prediction([50, 50, 100, 100])]

    def predict(tile):
        calls.append(tile.shape)
        return expected

    result, info = detect(image, predict, load_policy(phase))
    assert result is expected and calls == [image.shape]
    assert info["mode"] == "whole_scene"


def test_at_960_returns_unchanged_predictions():
    image = np.zeros((300, 960, 3), np.uint8)
    result = [prediction([1, 2, 30, 40], 0.01)]
    actual, info = detect(image, lambda tile: result, load_policy("inference"))
    assert actual is result and info["forward_passes"] == 1


def test_boundary_plate_remaps_once_and_suppresses_partial_duplicate():
    image = np.zeros((480, 1400, 3), np.uint8)
    # Target spans the first tile's right boundary; second tile sees it completely.
    source = [prediction([900, 100, 1030, 130], 0.8)]
    calls = []

    def predict(tile):
        calls.append(tile.shape)
        if len(calls) == 1:
            return source
        if len(calls) == 2:
            return [prediction([900, 100, 959, 130], 0.2)]
        return [
            prediction([460, 100, 590, 130], 0.95),
            prediction([970, 100, 1000, 130], 0.99),
        ]  # center in padding: reject

    result, info = detect(image, predict, load_policy("test"))
    assert info["tiles"] == 2 and info["forward_passes"] == 3
    assert result[0]["bbox"] == [900, 100, 1030, 130]
    assert result[0]["quad"] == [[900, 100], [1030, 100], [1030, 130], [900, 130]]
    assert result[0]["score"] == 0.95
    assert not any(r["score"] == 0.99 for r in result)
    # The low-score fragment has IoU<.5 and remains raw; the .25 work threshold
    # independently removes it, without changing original score calibration.
    assert sum(r["score"] >= 0.25 for r in result) == 1
    assert source[0]["score"] == 0.8  # Global merging never mutates source predictions.


def test_tiles_preserve_source_bytes_and_outer_edges():
    image = np.arange(1000 * 1100 * 3, dtype=np.uint8).reshape(1000, 1100, 3)
    expected = list(windows(1100, 1000, 960, 256))
    calls = []

    def predict(tile):
        calls.append(tile)
        if len(calls) > 1:
            x0, y0, x1, y1 = expected[len(calls) - 2]
            np.testing.assert_array_equal(tile, image[y0:y1, x0:x1])
        return []

    result, info = detect(image, predict, load_policy("inference"))
    assert result == [] and info["tiles"] == len(expected)
    assert calls[0] is image
