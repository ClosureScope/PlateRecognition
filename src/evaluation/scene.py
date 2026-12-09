"""Build one self-trained evaluation record, keeping GT OCR separate from detections."""

import cv2

from plate_recognition.pipeline.runtime import native_crop, recognize_crop, recognize_scene

from .io import image
from .metrics import normalize


def scene_truth(row):
    return [
        dict(text=normalize(p["text"]), quad=p.get("quad", p.get("raw_quad")), color=p["color"])
        for p in row["plates"]
    ]


def evaluate_scene(row, roots, detector, reader, color_reader=None):
    path = (roots[row["dataset"]] / row["path"]).resolve()
    if not path.is_relative_to(roots[row["dataset"]]):
        raise ValueError("Dataset path escapes its explicit root")
    bgr = image(path, row["sha256"])
    raw, predictions, failures = recognize_scene(bgr, detector, reader, color_reader)
    truth = scene_truth(row)
    gt_crops = []
    for reference in truth:
        result = dict(truth=reference["text"], text="", error=None)
        if color_reader is not None:
            result["truth_color"] = reference["color"]
        try:
            crop, _ = native_crop(bgr[..., ::-1].copy(), reference["quad"])
        except (ValueError, cv2.error) as error:
            result["error"] = str(error)
            if color_reader is not None:
                result.update(color="unknown", color_error=str(error))
        else:
            try:
                recognized = recognize_crop(reader, crop)
                recognized["text"] = normalize(recognized["text"])
                result.update(recognized)
            except (ValueError, cv2.error) as error:
                result["error"] = str(error)
            if color_reader is not None:
                try:
                    result.update(color_reader.predict(crop))
                except (ValueError, cv2.error) as error:
                    result.update(color="unknown", color_error=str(error))
        gt_crops.append(result)
    for prediction in predictions:
        prediction["text"] = normalize(prediction["text"])
    return dict(
        id=row["id"],
        input_sha256=row["sha256"],
        source=row["dataset"],
        truth=truth,
        raw_detections=[p for p in raw if p["score"] >= 0.25],
        detector_predictions=raw,
        detector_input=getattr(detector, "last_input", None),
        predictions=predictions,
        failures=failures,
        gt_crops=gt_crops,
    )
