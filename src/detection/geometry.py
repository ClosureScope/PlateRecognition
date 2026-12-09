"""Independent geometry primitives; source coordinates are continuous pixel edges."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Letterbox:
    source_width: int
    source_height: int
    size: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    def forward(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points, dtype=np.float64) * self.scale + [self.left, self.top]

    def inverse(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points, dtype=np.float64) - [self.left, self.top]) / self.scale

    @property
    def scale(self) -> np.ndarray:
        # Use actual rounded resize dimensions, not the ideal aspect ratio.
        return np.array(
            [self.resized_width / self.source_width, self.resized_height / self.source_height]
        )


def letterbox(bgr: np.ndarray, size: int) -> tuple[np.ndarray, Letterbox]:
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError("Expected nonempty HWC uint8 BGR image")
    if size < 32 or size % 8:
        raise ValueError("Input size must be >=32 and divisible by 8")
    h, w = bgr.shape[:2]
    r = min(size / w, size / h)
    rw, rh = max(1, round(w * r)), max(1, round(h * r))
    left, top = (size - rw) // 2, (size - rh) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top : top + rh, left : left + rw] = cv2.resize(bgr, (rw, rh))
    return canvas, Letterbox(w, h, size, rw, rh, left, top)


def validate_quad(points: np.ndarray) -> np.ndarray:
    """Validate supplied semantic TL/TR/BR/BL order; never relabel a bad prediction."""
    q = np.asarray(points, dtype=np.float64)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError("Quad must contain four finite xy points")
    edges = np.roll(q, -1, axis=0) - q
    cross = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if not np.all(cross > 1e-6) or cv2.contourArea(q.astype(np.float32)) < 1:
        raise ValueError("Quad is degenerate, reversed, concave or self-intersecting")
    return q


def adapt_corner_order(points: np.ndarray, declared_order: tuple[str, ...]) -> np.ndarray:
    """Reorder a known backend/dataset order. Unknown orders must fail explicitly."""
    target = ("TL", "TR", "BR", "BL")
    if len(declared_order) != 4 or set(declared_order) != set(target):
        raise ValueError("Explicit four-corner order is required")
    return validate_quad(np.asarray(points)[[declared_order.index(k) for k in target]])


def box_iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    others = np.asarray(others, dtype=float).reshape(-1, 4)
    box = np.asarray(box, dtype=float)
    inter = np.maximum(
        0, np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])
    ).prod(axis=1)
    area = np.maximum(0, box[2:] - box[:2]).prod()
    areas = np.maximum(0, others[:, 2:] - others[:, :2]).prod(axis=1)
    return inter / np.maximum(area + areas - inter, 1e-12)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    if not 0 <= threshold <= 1:
        raise ValueError("NMS IoU must be in [0,1]")
    order = np.argsort(-np.asarray(scores), kind="stable")
    keep = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        order = order[1:][box_iou(boxes[i], boxes[order[1:]]) <= threshold]
    return keep
