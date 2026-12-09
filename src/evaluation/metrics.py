"""Text-only scores using the original text-blind maximum-cardinality matching."""

from collections import Counter

from plate_recognition.recognition.sequence.model import edit_distance

from .matching import match

SEPARATORS = str.maketrans("", "", " ·•-.")


def normalize(text):
    return text.translate(SEPARATORS)


def selected_outputs(record):
    """Every working-threshold detection counts, including failed/empty OCR."""
    observed = {tuple(v for point in p["quad"] for v in point): p for p in record["predictions"]}
    outputs = []
    for detection in record.get("raw_detections", record["predictions"]):
        key = tuple(v for point in detection["quad"] for v in point)
        prediction = observed.get(key)
        error = prediction.get("ocr_error") if prediction else "rectification_failed"
        outputs.append(
            dict(
                detection,
                text=prediction.get("text", "") if prediction and not error else "",
                error=error,
            )
        )
    return outputs


def summarize_text(records):
    counts = Counter()
    for record in records:
        truth = record["truth"]
        predictions = selected_outputs(record)
        pairs = match(predictions, truth)
        found = {t: p for p, t, _ in pairs}
        matched = {p for p, _, _ in pairs}
        counts.update(
            scenes=1,
            targets=len(truth),
            outputs=len(predictions),
            errors=int(bool(record["failures"])),
            unmatched_output_characters=sum(
                len(p["text"]) for i, p in enumerate(predictions) if i not in matched
            ),
        )
        for index, reference in enumerate(truth):
            predicted = predictions[found[index]]["text"] if index in found else ""
            counts.update(
                correct=int(predicted == reference["text"]),
                edits=edit_distance(reference["text"], predicted),
                characters=len(reference["text"]),
            )
        counts["scene_correct"] += int(
            len(predictions) == len(truth)
            and len(found) == len(truth)
            and all(predictions[found[i]]["text"] == t["text"] for i, t in enumerate(truth))
        )
        for crop in record["gt_crops"]:
            counts.update(
                gt_targets=1,
                gt_correct=int(crop["text"] == crop["truth"]),
                gt_edits=edit_distance(crop["truth"], crop["text"]),
                gt_characters=len(crop["truth"]),
                gt_errors=int(bool(crop.get("error"))),
            )

    def ratio(a, b):
        return counts[a] / counts[b] if counts[b] else None

    return dict(
        counts,
        e2e_exact_recall=ratio("correct", "targets"),
        e2e_exact_precision=ratio("correct", "outputs"),
        e2e_reference_cer=ratio("edits", "characters"),
        e2e_cer_with_unmatched_outputs=(counts["edits"] + counts["unmatched_output_characters"])
        / counts["characters"]
        if counts["characters"]
        else None,
        scene_all_correct=ratio("scene_correct", "scenes"),
        gt_exact=ratio("gt_correct", "gt_targets"),
        gt_cer=ratio("gt_edits", "gt_characters"),
    )
