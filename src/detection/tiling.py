"""Complete native overlapping tiles, original-coordinate merge and phase separation."""

import hashlib
import json
from pathlib import Path

import numpy as np

from plate_recognition.detection.geometry import nms

CONFIG = Path(__file__).resolve().parents[2] / "configs/detector-input-policy.json"


def load_policy(phase):
    if phase not in {"train", "val", "validation", "test", "inference"}:
        raise ValueError("Unknown detector phase: " + phase)
    content = CONFIG.read_bytes()
    policy = json.loads(content)
    if (
        policy["schema"] != "detector-input-policy-1"
        or set(policy["tile_phases"]) != {"test", "inference"}
        or policy["tile_size"] != 960
        or policy["whole_scene_long_edge"] != 960
        or type(policy["overlap"]) is not int
        or not 0 < policy["overlap"] < 960
        or type(policy["whole_scene_fallback"]) is not bool
        or not 0 <= policy["merge_iou"] <= 1
        or type(policy["max_detections"]) is not int
        or policy["max_detections"] < 1
    ):
        raise ValueError("Invalid detector tile policy")
    return dict(policy, phase=phase, config_sha256=hashlib.sha256(content).hexdigest())


def starts(length, size, overlap):
    if length < 1 or size < 1 or not 0 <= overlap < size:
        raise ValueError("Invalid tile dimensions")
    return sorted(set(range(0, max(1, length - size), size - overlap)) | {max(0, length - size)})


def windows(width, height, size, overlap):
    for y in starts(height, size, overlap):
        for x in starts(width, size, overlap):
            yield x, y, min(width, x + size), min(height, y + size)


def detect(bgr, predict, policy):
    """predict performs the existing <=960 forward; tiles never shrink their pixels.

    A whole-scene pass supplements overlap tiles for plates wider than the overlap
    or tile itself. Boundary candidates are not discarded: a complete candidate
    from an overlapping tile competes by its original score in global bbox NMS.
    """
    height, width = bgr.shape[:2]
    tiled = policy["phase"] in policy["tile_phases"] and max(width, height) > policy["tile_size"]
    if not tiled:
        result = predict(bgr)
        return result, dict(
            mode="whole_scene",
            tiles=0,
            forward_passes=1,
            source_dimensions=[width, height],
            candidates=len(result),
            merged_candidates=len(result),
        )
    candidates = predict(bgr) if policy["whole_scene_fallback"] else []
    boxes = list(windows(width, height, policy["tile_size"], policy["overlap"]))
    for x0, y0, x1, y1 in boxes:
        for prediction in predict(bgr[y0:y1, x0:x1]):
            box = np.asarray(prediction["bbox"], dtype=float)
            quad = np.asarray(prediction["quad"], dtype=float)
            # Exclude proposals centered in right/bottom padding, not boundary plates.
            cx, cy = (box[:2] + box[2:]) / 2
            if not (0 <= cx < x1 - x0 and 0 <= cy < y1 - y0):
                continue
            candidates.append(
                dict(
                    prediction,
                    bbox=(box + [x0, y0, x0, y0]).tolist(),
                    quad=(quad + [x0, y0]).tolist(),
                )
            )
    if candidates:
        indices = nms(
            np.asarray([p["bbox"] for p in candidates]),
            np.asarray([p["score"] for p in candidates]),
            policy["merge_iou"],
        )
        result = [candidates[i] for i in indices[: policy["max_detections"]]]
    else:
        result = []
    return result, dict(
        mode="native_tiles",
        tiles=len(boxes),
        forward_passes=len(boxes) + int(policy["whole_scene_fallback"]),
        tile_size=policy["tile_size"],
        overlap=policy["overlap"],
        source_dimensions=[width, height],
        candidates=len(candidates),
        merged_candidates=len(result),
    )
