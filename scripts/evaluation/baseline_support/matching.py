"""Original text-blind maximum-cardinality polygon IoU matching."""

import cv2
import numpy as np


def polygon(truth):
    if "quad" in truth:
        points = np.asarray(truth["quad"], np.float32)
    else:
        x, y, w, h, angle = truth["rotated_rect"]
        points = cv2.boxPoints(((x, y), (w, h), angle))
    return cv2.convexHull(points).reshape(-1, 2)


def iou(a, b):
    a, b = cv2.convexHull(np.asarray(a, np.float32)), cv2.convexHull(np.asarray(b, np.float32))
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - intersection
    return max(0.0, float(intersection / union)) if union > 0 else 0.0


def match(predictions, truth):
    """Maximum cardinality IoU>=.5 assignment; text never enters localization matching."""
    overlaps = [[iou(p["quad"], polygon(t)) for t in truth] for p in predictions]
    owners = {}

    def augment(p, seen):
        for t in sorted(range(len(truth)), key=lambda t: (-overlaps[p][t], t)):
            if overlaps[p][t] < 0.5 or t in seen:
                continue
            seen.add(t)
            if t not in owners or augment(owners[t], seen):
                owners[t] = p
                return True
        return False

    for p in range(len(predictions)):
        augment(p, set())
    return sorted((p, t, overlaps[p][t]) for t, p in owners.items())
