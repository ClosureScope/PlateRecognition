"""Color quality is independent of OCR text and retains missed/failed GT targets."""

from plate_recognition.evaluation.color_metrics import summarize_color

Q = [[0, 0], [20, 0], [20, 10], [0, 10]]


def test_color_scores_do_not_depend_on_ocr_success():
    record = dict(
        truth=[dict(quad=Q, color="blue", text="京A12345")],
        predictions=[dict(quad=Q, color="blue", text="", ocr_error="failed")],
        raw_detections=[dict(quad=Q, score=0.9)],
        gt_crops=[dict(color="blue", text="", error="OCR failed")],
    )
    result = summarize_color([record])
    assert result["gt_accuracy"] == result["e2e_color_recall"] == 1
    record["predictions"] = []
    record["gt_crops"] = [dict(color="unknown", color_error="crop failed")]
    result = summarize_color([record])
    assert result["gt_targets"] == result["e2e_targets"] == 1
    assert result["gt_accuracy"] == result["e2e_color_recall"] == 0
    assert result["gt_confusion_matrix"][0][-1] == 1


def test_branches_receive_native_crop_and_no_detection_skips_color():
    import numpy as np

    from plate_recognition.pipeline.runtime import recognize_scene
    from plate_recognition.preprocessing.ocr_scale import load_policy, prepare_ocr_input

    sizes = []

    class Color:
        def predict(self, crop):
            sizes.append(list(crop.shape[:2]))
            return dict(color="blue")

    class OCR:
        def recognize_with_metadata(self, crop):
            _, metadata = prepare_ocr_input(crop, load_policy("test"))
            return dict(text="京A12345", ocr_input=metadata)

    scene = np.zeros((160, 400, 3), np.uint8)
    raw, outputs, _ = recognize_scene(scene, lambda _: [], OCR(), Color())
    assert not raw and not outputs and not sizes

    def detector(_):
        return [dict(quad=[[0, 0], [349, 0], [349, 113], [0, 113]], score=0.9)]

    _, outputs, _ = recognize_scene(scene, detector, OCR(), Color())
    assert sizes == [[114, 350]]
    assert outputs[0]["ocr_input"]["valid_content_dimensions"][1] == 113
