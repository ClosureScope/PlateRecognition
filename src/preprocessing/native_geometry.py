"""Native crop geometry from unchanged, finite, in-image source corners."""

import math

import numpy as np

from plate_recognition.detection.geometry import validate_quad


def crop_geometry(points, width, height):
    original = np.asarray(points, dtype=np.float64)
    if original.shape != (4, 2) or not np.isfinite(original).all():
        raise ValueError("Four finite source corners required")
    if width < 1 or height < 1:
        raise ValueError("Empty source image")
    if np.any(original < [0, 0]) or np.any(original > [width - 1, height - 1]):
        raise ValueError("Source corners out of image bounds; refilter originals before cropping")
    center = original.mean(axis=0)
    q = original[np.argsort(np.arctan2(original[:, 1] - center[1], original[:, 0] - center[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    validate_quad(q)
    if q[0, 1] + q[1, 1] >= q[2, 1] + q[3, 1] or (q[0, 0] + q[3, 0] >= q[1, 0] + q[2, 0]):
        raise ValueError("Ambiguous corner orientation")
    edges = [math.dist(q[i], q[(i + 1) % 4]) for i in range(4)]
    dimensions = [1 + math.ceil(max(edges[0::2])), 1 + math.ceil(max(edges[1::2]))]
    return dict(
        ordered_quad=q.tolist(),
        dimensions=dimensions,
        policy="unchanged source corners; native perspective warp; invalid geometry rejected",
    )
