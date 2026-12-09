"""Shared detector long-edge resizing and bottom/right stride padding dimensions."""

import math

RESIZED_PROFILE = "scene-long-edge-960-area-linear-bottom-right-pad-v2"


def content_wh(width, height, long_edge=None):
    if long_edge is None:
        return width, height
    if type(long_edge) is not int or long_edge < 32:
        raise ValueError("Long edge must be an integer >=32")
    scale = long_edge / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def input_wh(width, height, long_edge=None):
    width, height = content_wh(width, height, long_edge)
    return math.ceil(width / 32) * 32, math.ceil(height / 32) * 32


def resize_scene(bgr, long_edge=None):
    """Resize content to the requested long edge; pad separately, never stretch.

    Preserve historical INTER_AREA downsampling exactly. Small scenes use
    INTER_LINEAR enlargement; already-sized images retain their original bytes.
    """
    height, width = bgr.shape[:2]
    target = content_wh(width, height, long_edge)
    if target == (width, height):
        return bgr
    import cv2

    interpolation = cv2.INTER_LINEAR if max(target) > max(width, height) else cv2.INTER_AREA
    return cv2.resize(bgr, target, interpolation=interpolation)
