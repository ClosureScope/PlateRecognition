"""Independent color accuracy on GT crops and geometrically matched detections."""

from .matching import match

CLASSES = ("blue", "green", "yellow")


def summarize_color(records):
    confusion = [[0] * 4 for _ in CLASSES]
    gt_total = gt_correct = total = correct = outputs = 0
    for record in records:
        truth, predictions = record["truth"], record["predictions"]
        found = {t: predictions[p] for p, t, _ in match(predictions, truth)}
        outputs += len(record["raw_detections"])
        for index, target in enumerate(truth):
            total += 1
            prediction = found.get(index, {})
            label = prediction.get("color", "unknown")
            correct += int(label == target["color"] and not prediction.get("color_error"))
        if len(record["gt_crops"]) != len(truth):
            raise ValueError("Every GT target needs a color result, including crop failures")
        for target, crop in zip(truth, record["gt_crops"], strict=True):
            gt_total += 1
            label = crop.get("color", "unknown")
            if crop.get("color_error") or label not in CLASSES:
                label = "unknown"
            gt_correct += int(label == target["color"])
            confusion[CLASSES.index(target["color"])][(*CLASSES, "unknown").index(label)] += 1
    recall = [sum(row) and row[i] / sum(row) for i, row in enumerate(confusion)]
    return dict(
        classes=list(CLASSES),
        prediction_columns=[*CLASSES, "unknown"],
        gt_targets=gt_total,
        gt_correct=gt_correct,
        gt_accuracy=gt_correct / gt_total if gt_total else None,
        gt_confusion_matrix=confusion,
        gt_class_recall=[r if sum(row) else None for r, row in zip(recall, confusion, strict=True)],
        gt_balanced_accuracy=sum(r for r, row in zip(recall, confusion, strict=True) if sum(row))
        / sum(bool(sum(row)) for row in confusion)
        if gt_total
        else None,
        e2e_targets=total,
        e2e_correct=correct,
        e2e_color_recall=correct / total if total else None,
        selected_detections=outputs,
        e2e_color_precision=correct / outputs if outputs else None,
        policy=(
            "GT color labels only; text-blind polygon matching; "
            "misses/crop or Color failures count incorrect; "
            "OCR correctness never gates color scores"
        ),
    )
