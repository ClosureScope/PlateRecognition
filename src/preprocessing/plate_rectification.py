"""Native perspective rectification from the evaluated pipeline; resamples pixels.

Validate/order source corners with native_geometry.crop_geometry before calling.
"""

import math

import cv2
import numpy as np
from PIL import Image


def rectify(rgb, quad):
    q = np.asarray(quad, dtype=np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError("Invalid source quad")
    # Ceil edge lengths: original sampling scale, no fixed target/max-size clamp.
    width = 1 + math.ceil(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
    height = 1 + math.ceil(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
    if min(width, height) < 2:
        raise ValueError("Degenerate crop")
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(q, target)
    crop = cv2.warpPerspective(
        rgb, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return Image.fromarray(crop), matrix.tolist()
