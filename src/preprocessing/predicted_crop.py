"""Prediction-only boundary padding; original geometry and strict GT checks remain intact."""

import math

import cv2
import numpy as np

from plate_recognition.detection.geometry import validate_quad
from plate_recognition.preprocessing.native_geometry import crop_geometry
from plate_recognition.preprocessing.plate_rectification import rectify

POLICY = dict(
    name="predicted-quad-border-replicate-v1",
    corners="preserve original predictions; no clamping",
    border_mode="BORDER_REPLICATE",
    validity="nearest-neighbor source-pixel-center mask; not character completeness",
    max_outside_crop_pixels_per_source_pixel=4,
    max_outside_crop_edge_per_source_diagonal=2,
    ground_truth="strict in-image source corners; unchanged",
)


def _outside_geometry(points, width, height):
    center = points.mean(axis=0)
    q = points[np.argsort(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    validate_quad(q)
    if q[0, 1] + q[1, 1] >= q[2, 1] + q[3, 1] or q[0, 0] + q[3, 0] >= q[1, 0] + q[2, 0]:
        raise ValueError("Ambiguous corner orientation")
    # Bound allocation before float32 conversion and perspective rasterization.
    edges = [math.dist(q[i], q[(i + 1) % 4]) for i in range(4)]
    limit = POLICY["max_outside_crop_edge_per_source_diagonal"] * math.hypot(width, height)
    if not all(math.isfinite(edge) and edge <= limit for edge in edges):
        raise ValueError("Predicted crop exceeds source-relative allocation limits")
    q32 = q.astype(np.float32)
    validate_quad(q32)
    # Match rectify's float32 edge-length rounding exactly.
    edges = [float(np.linalg.norm(q32[i] - q32[(i + 1) % 4])) for i in range(4)]
    dimensions = [1 + math.ceil(max(edges[0::2])), 1 + math.ceil(max(edges[1::2]))]
    if math.prod(dimensions) > POLICY["max_outside_crop_pixels_per_source_pixel"] * width * height:
        raise ValueError("Predicted crop exceeds source-relative allocation limits")
    frame = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    area, _ = cv2.intersectConvexConvex(q32, frame)
    if area <= 0:
        raise ValueError("Predicted quad has no visible source area")
    return dict(
        ordered_quad=q.tolist(),
        dimensions=dimensions,
        policy="unchanged predicted corners; native perspective warp with source boundary padding",
    )


def predicted_crop(rgb, points):
    """Try OCR/Color on a geometrically valid prediction even when corners leave the source.

    The validity mask only measures sampled source coverage. It cannot establish
    whether characters are complete, and is never used to invent missing text.
    """
    height, width = rgb.shape[:2]
    original = np.asarray(points, dtype=np.float64)
    if original.shape != (4, 2) or not np.isfinite(original).all():
        raise ValueError("Four finite source corners required")
    if width < 1 or height < 1:
        raise ValueError("Empty source image")
    outside = bool(np.any(original < [0, 0]) or np.any(original > [width - 1, height - 1]))
    geometry = (
        _outside_geometry(original, width, height)
        if outside
        else crop_geometry(original, width, height)
    )
    image, matrix = rectify(rgb, geometry["ordered_quad"])
    crop = np.asarray(image)
    crop_h, crop_w = crop.shape[:2]
    bounds = [0, 0, crop_w, crop_h]
    valid_pixels = crop_w * crop_h
    if outside:
        # Constant-zero mask padding distinguishes real pixels from replicated color.
        mask = cv2.warpPerspective(
            np.ones((height, width), np.uint8),
            np.asarray(matrix),
            (crop_w, crop_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid_pixels = cv2.countNonZero(mask)
        if not valid_pixels:
            raise ValueError("Predicted crop contains no sampled source pixels")
        x, y, w, h = cv2.boundingRect(mask)
        bounds = [x, y, x + w, y + h]
    return crop, dict(
        geometry,
        dimensions=[crop_w, crop_h],
        source_to_crop=matrix,
        source_dimensions=[width, height],
        prediction_crop_policy=POLICY["name"],
        out_of_bounds=outside,
        outside_ltrb=[
            max(0.0, -float(original[:, 0].min())),
            max(0.0, -float(original[:, 1].min())),
            max(0.0, float(original[:, 0].max()) - (width - 1)),
            max(0.0, float(original[:, 1].max()) - (height - 1)),
        ],
        border_mode=POLICY["border_mode"],
        valid_pixels=valid_pixels,
        valid_fraction=valid_pixels / (crop_w * crop_h),
        valid_bounds_xyxy=bounds,
    )
