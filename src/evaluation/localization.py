"""Original bbox/quad AP and corner metrics, extracted without public model code."""

import numpy as np


def ordered(points):
    q = np.asarray(points, dtype=np.float64)
    assert q.shape == (4, 2) and np.isfinite(q).all()
    center = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - center[1], q[:, 0] - center[0]))]
    return np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)


def bbox(points):
    q = np.asarray(points)
    return [*q.min(axis=0).tolist(), *(q.max(axis=0) + 1).tolist()]


def module_localization(records, match, native=False):
    """AP uses detector scores, never OCR confidence; P/R retains official thresholds."""
    import cv2

    targets = detections = localized = matched_corners = 0
    error_sum = 0.0
    thresholds = [0.05, 0.1]
    whole = {str(t): 0 for t in thresholds}
    corners = {str(t): 0 for t in thresholds}
    ranked, references, overlap = [], {}, {}
    for record in records:
        sid = record["id"]
        assert sid not in references
        truth = record["truth"]
        references[sid] = truth
        raw = record["predictions"] if native else record["raw_detections"]
        # For native models AP includes low-floor boxes, while operating P/R uses .25.
        active = [p for p in raw if not native or p["score"] >= 0.25]
        targets += len(truth)
        detections += len(active)
        pairs = match(active, truth)
        localized += len(pairs)
        for p, t, _ in pairs:
            gt, prediction = ordered(truth[t]["quad"]), ordered(active[p]["quad"])
            diagonal = np.linalg.norm(gt.max(axis=0) - gt.min(axis=0) + 1)
            errors = np.linalg.norm(prediction - gt, axis=1) / diagonal
            error_sum += float(errors.sum())
            matched_corners += 4
            for threshold in thresholds:
                correct = errors <= threshold
                corners[str(threshold)] += int(correct.sum())
                whole[str(threshold)] += int(correct.all())
        gt_polys = [cv2.convexHull(np.asarray(t["quad"], np.float32)) for t in truth]
        gt_boxes = [np.asarray(t.get("bbox", bbox(t["quad"])), dtype=float) for t in truth]
        for index, prediction in enumerate(raw):
            score = prediction["score"]
            assert score is not None and np.isfinite(score), "Detection score required for AP"
            ranked.append((float(score), sid, index))
            polygon = cv2.convexHull(np.asarray(prediction["quad"], np.float32))
            box = np.asarray(prediction.get("bbox", bbox(prediction["quad"])), dtype=float)
            quad_iou, box_iou = [], []
            for gt_poly, gt_box in zip(gt_polys, gt_boxes, strict=True):
                intersection = cv2.intersectConvexConvex(polygon, gt_poly)[0]
                union = cv2.contourArea(polygon) + cv2.contourArea(gt_poly) - intersection
                quad_iou.append(max(0.0, float(intersection / union)) if union > 0 else 0.0)
                area = np.prod(
                    np.maximum(0, np.minimum(box[2:], gt_box[2:]) - np.maximum(box[:2], gt_box[:2]))
                )
                total = (
                    np.prod(np.maximum(0, box[2:] - box[:2]))
                    + np.prod(np.maximum(0, gt_box[2:] - gt_box[:2]))
                    - area
                )
                box_iou.append(float(area / total) if total > 0 else 0.0)
            overlap[sid, index] = dict(quad=quad_iou, bbox=box_iou)
    ranked.sort(key=lambda row: -row[0])
    aps = {}
    for geometry in ["bbox", "quad"]:
        values = {}
        for threshold in np.round(np.arange(0.5, 1, 0.05), 2):
            owners = {sid: set() for sid in references}
            flags = []
            for _score, sid, index in ranked:
                ious = overlap[sid, index][geometry]
                available = [
                    int(t)
                    for t in np.argsort(-np.asarray(ious), kind="stable")
                    if t not in owners[sid]
                ]
                selected = available[0] if available and ious[available[0]] >= threshold else None
                if selected is not None:
                    owners[sid].add(selected)
                flags.append(int(selected is not None))
            tp = np.cumsum(flags)
            fp = np.cumsum(1 - np.asarray(flags, dtype=int))
            recall = tp / targets if targets else np.zeros_like(tp)
            precision = tp / np.maximum(1, tp + fp)
            rr, pp = np.r_[0.0, recall, 1.0], np.r_[0.0, precision, 0.0]
            pp = np.maximum.accumulate(pp[::-1])[::-1]
            values[str(threshold)] = float(np.sum(np.diff(rr) * pp[1:])) if targets else None
        aps[geometry] = dict(
            ap50=values["0.5"],
            ap50_95=float(np.mean(list(values.values()))) if targets else None,
            ap_by_iou=values,
        )
    return dict(
        targets=targets,
        detections=detections,
        localized=localized,
        precision=localized / detections if detections else None,
        recall=localized / targets if targets else None,
        ap=aps,
        corner_nme_matched=error_sum / matched_corners if matched_corners else None,
        corner_nme_matched_plates=matched_corners // 4,
        four_corner_accuracy={k: v / targets if targets else None for k, v in whole.items()},
        four_corner_correct=whole,
        pck_all_targets={k: v / (4 * targets) if targets else None for k, v in corners.items()},
        corner_correct=corners,
        definition="Ranked all-points AP, IoU .50:.05:.95, not official COCO 101-point AP. "
        "Operating quad P/R: text-blind IoU>=.5. All-four@5% and PCK include misses; "
        "NME uses localized targets. Canonical TL/TR/BR/BL; GT bbox diagonal with +1.",
        detection_scores="Native YOLO score (floor .001)",
    )
