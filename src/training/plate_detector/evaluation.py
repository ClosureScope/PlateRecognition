"""Single-class detection metrics with confidence-ranked, one-to-one box matching."""

import numpy as np

from plate_recognition.detection.geometry import box_iou, validate_quad


def evaluate_records(records: list[dict], confidence: float = 0.5) -> dict:
    total = sum(len(r["truth"]) for r in records)
    by_id = {r["id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate evaluation image ID")
    ranked = sorted(
        [(p["score"], r["id"], i, p) for r in records for i, p in enumerate(r["predictions"])],
        key=lambda x: -x[0],
    )
    thresholds = np.round(np.arange(0.5, 1.0, 0.05), 2)
    aps, main_matches, main_curve = [], [], []
    for threshold in thresholds:
        used = {r["id"]: set() for r in records}
        flags, matches = [], []
        for score, sid, index, pred in ranked:
            truth = by_id[sid]["truth"]
            overlaps = box_iou(pred["bbox"], [t["bbox"] for t in truth])
            available = [j for j in np.argsort(-overlaps, kind="stable") if j not in used[sid]]
            match = int(available[0]) if available and overlaps[available[0]] >= threshold else None
            if match is not None:
                used[sid].add(match)
            flags.append(int(match is not None))
            matches.append((score, sid, index, match))
        tp = np.cumsum(flags)
        fp = np.cumsum(1 - np.array(flags, int))
        recall = tp / total if total else np.zeros_like(tp, float)
        precision = tp / np.maximum(tp + fp, 1)
        # All-points precision-envelope integral, not COCO's 101-point evaluator.
        if total:
            rr = np.r_[0.0, recall, 1.0]
            pp = np.r_[0.0, precision, 0.0]
            pp = np.maximum.accumulate(pp[::-1])[::-1]
            ap = float(np.sum(np.diff(rr) * pp[1:]))
        else:
            ap = None
        aps.append(ap)
        if threshold == 0.5:
            main_matches = matches
            main_curve = [
                {"score": p[0], "recall": float(r), "precision": float(s)}
                for p, r, s in zip(ranked, recall, precision, strict=True)
            ]
    active = [m for m in main_matches if m[0] >= confidence]
    tp = sum(m[3] is not None for m in active)
    fp, fn = len(active) - tp, total - tp
    negative = [r for r in records if not r["truth"]]
    negative_fp = sum(sum(p["score"] >= confidence for p in r["predictions"]) for r in negative)
    negative_affected = sum(
        any(p["score"] >= confidence for p in r["predictions"]) for r in negative
    )
    corner_errors, valid_quads = [], 0
    for _, sid, index, match in active:
        if match is None:
            continue
        record = by_id[sid]
        p = np.asarray(record["predictions"][index]["quad"])
        gt = record["truth"][match]
        box = np.array(gt["bbox"])
        diagonal = np.linalg.norm(box[2:] - box[:2])
        corner_errors.append(float(np.linalg.norm(p - gt["quad"], axis=1).mean() / diagonal))
        try:
            q = validate_quad(p)
            if np.any(q < 0) or np.any(q > [record["width"], record["height"]]):
                raise ValueError("Out of frame")
            valid_quads += 1
        except ValueError:
            pass
    return {
        "images": len(records),
        "truth_plates": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "confidence": confidence,
        "matching_iou": 0.5,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / total if total else None,
        "ap50": aps[0],
        "ap50_95": float(np.mean(aps)) if total else None,
        "ap_by_iou": dict(zip(map(str, thresholds), aps, strict=True)),
        "negative_images": len(negative),
        "negative_fp": negative_fp,
        "negative_affected_images": negative_affected,
        "negative_image_fpr": negative_affected / len(negative) if negative else None,
        "corner_nme": float(np.mean(corner_errors)) if corner_errors else None,
        "corner_matched_plates": len(corner_errors),
        "valid_quad_matches": valid_quads,
        "corner_denominator": "GT axis-aligned bbox diagonal; mean of four semantic L2 errors",
        "ap_definition": "all-points precision-envelope area, one class; not official COCO AP",
        "pr_curve": main_curve,
    }
