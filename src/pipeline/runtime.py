"""YOLO P2 -> native rectification -> phase-specific OCR scale policy -> SVTR."""

import math
from pathlib import Path

import cv2
import numpy as np
import torch

from plate_recognition.detection.cpu_execution import configure_threads
from plate_recognition.detection.execution import (
    apply_precision,
    configure_execution,
    require_bf16_device,
)
from plate_recognition.detection.predictions import prediction_arrays
from plate_recognition.detection.resolution import resize_scene
from plate_recognition.detection.tiling import detect as detect_tiles
from plate_recognition.detection.tiling import load_policy as detector_policy
from plate_recognition.detection.yolo11 import load_library
from plate_recognition.preprocessing.native_geometry import crop_geometry
from plate_recognition.preprocessing.ocr_scale import load_policy, prepare_ocr_input
from plate_recognition.preprocessing.plate_rectification import rectify
from plate_recognition.preprocessing.predicted_crop import predicted_crop
from plate_recognition.recognition.sequence.inputs import collate_native
from plate_recognition.recognition.sequence.model import decode
from plate_recognition.recognition.sequence.native import ORDINARY_VOCABULARY, build_native


def native_crop(rgb, points):
    height, width = rgb.shape[:2]
    geometry = crop_geometry(points, width, height)
    image, matrix = rectify(rgb, np.asarray(geometry["ordered_quad"]))
    return np.asarray(image), dict(geometry, source_to_crop=matrix)


class SVTRReader:
    def __init__(self, checkpoint, device="cpu", phase="inference"):
        self.input_policy = load_policy(phase)
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["config"]["job"]["architecture"] != "svtr":
            raise ValueError("Only the selected native SVTR checkpoint is accepted")
        self.vocabulary = state["config"]["vocabulary"]
        if list(self.vocabulary) != list(ORDINARY_VOCABULARY):
            raise ValueError("Expected the final 65-symbol vocabulary in its original order")
        self.model = build_native("svtr", len(self.vocabulary) + 1)
        self.model.load_state_dict(state["model"], strict=True)
        self.model = self.model.float().to(self.device).eval()

    @torch.inference_mode()
    def recognize_with_metadata(self, rgb):
        rgb, metadata = prepare_ocr_input(rgb, self.input_policy)
        values = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 127.5 - 1
        images, sizes, _, _, rows = collate_native([(values, torch.zeros(0, dtype=torch.long), {})])
        metadata.update(
            model_input_dimensions=rows[0]["model_input_dimensions"],
            ctc_extent_dimensions=rows[0]["ctc_extent_dimensions"],
        )
        logits, lengths = self.model(images.to(self.device), sizes.to(self.device))
        return dict(text=decode(logits, lengths, self.vocabulary)[0], ocr_input=metadata)

    def __call__(self, rgb):
        return self.recognize_with_metadata(rgb)["text"]


class NativeDetector:
    def __init__(
        self,
        checkpoint,
        device="cpu",
        precision="fp32",
        phase="inference",
        *,
        cache_dir=None,
        threads=None,
    ):
        threads = configure_threads(device, threads)
        self.execution = dict(cpu_threads=threads, detector_fused=False)
        self.input_policy = detector_policy(phase)
        self.last_input = None
        factory = load_library(cache_dir)
        from ultralytics.models.yolo.pose import PoseValidator
        from ultralytics.nn.tasks import PoseModel

        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Detector device must be CPU or CUDA")
        if precision == "bf16":
            require_bf16_device(device)
        configure_execution(precision)
        self.model = factory(str(Path(checkpoint)), task="pose").model.float()
        # Checkpoint class can encode BF16; an explicit FP32 CPU run must reset it.
        if precision == "fp32":
            self.model.__class__ = PoseModel
        apply_precision(self.model, precision)
        head = self.model.model[-1]
        if head.nc != 1 or list(head.kpt_shape) != [4, 3]:
            raise ValueError("Expected one plate class and four annotated corners")
        if self.model.stride.tolist() != [4, 8, 16, 32]:
            raise ValueError("Expected the latest four-scale P2 detector")
        self.model = self.model.to(self.device).eval()
        self.validator = PoseValidator(
            args=dict(conf=0.001, iou=0.5, max_det=3000, task="pose", agnostic_nms=False)
        )
        self.validator.nc, self.validator.kpt_shape, self.validator.end2end = 1, [4, 3], False
        if self.device.type == "cpu":
            self.model.fuse(verbose=False)
            # Fusion replaces convolution parameters: apply the layout afterwards.
            self._initialize_cpu_executor()
            self.execution.update(
                detector_fused=True,
                tile_batch_size=1,
                input_buffer_reuse=True,
                channels_last=True,
            )

    def _initialize_cpu_executor(self):
        from plate_recognition.detection.cpu_execution import CPUPredictor

        self.model.to(memory_format=torch.channels_last)
        self.cpu_executor = CPUPredictor(self.model, self.validator)

    @torch.inference_mode()
    def __call__(self, bgr):
        if self.device.type == "cuda":
            result, self.last_input = detect_tiles(bgr, self._predict_cuda, self.input_policy)
        else:
            executor = self.cpu_executor
            executor.reset_timings()
            result, self.last_input = detect_tiles(bgr, executor, self.input_policy)
            self.last_input.update(
                forward_calls=executor.calls,
                tile_batch_size=1,
                cpu_stage_seconds=dict(executor.timings),
                input_buffer_reuse=True,
                channels_last=True,
            )
        return result

    @torch.inference_mode()
    def _predict_cuda(self, bgr):
        if self.device.type != "cuda":
            raise ValueError("CUDA prediction requires a CUDA detector")
        height, width = bgr.shape[:2]
        image = resize_scene(bgr, 960)
        th, tw = image.shape[:2]
        padded = np.full((math.ceil(th / 32) * 32, math.ceil(tw / 32) * 32, 3), 114, np.uint8)
        padded[:th, :tw] = image[..., ::-1]
        tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1)))
        tensor = tensor.unsqueeze(0).to(self.device).float() / 255
        boxes, points, scores = prediction_arrays(self.validator.postprocess(self.model(tensor)))[0]
        boxes /= np.asarray([tw / width, th / height, tw / width, th / height])
        points[..., :2] /= np.asarray([tw / width, th / height])
        if not all(np.isfinite(value).all() for value in (boxes, points, scores)):
            raise ValueError("Nonfinite detector output")
        return [
            dict(bbox=box.tolist(), quad=quad[:, :2].tolist(), score=float(score))
            for box, quad, score in zip(boxes, points, scores, strict=True)
        ]


def recognize_crop(reader, rgb):
    """Retain input metadata when provided; lightweight injected readers stay supported."""
    method = getattr(reader, "recognize_with_metadata", None)
    return method(rgb) if method is not None else dict(text=reader(rgb))


def recognize_scene(bgr, detector, reader, color_reader=None):
    raw = detector(bgr)
    rgb = bgr[..., ::-1].copy()
    outputs, failures = [], []
    for index, prediction in enumerate(raw):
        if prediction["score"] < 0.25:
            continue
        try:
            crop, geometry = predicted_crop(rgb, prediction["quad"])
        except (ValueError, cv2.error) as error:
            failures.append(dict(detection=index, error=str(error)))
            continue
        output = dict(prediction, crop_geometry=geometry)
        try:
            output.update(recognize_crop(reader, crop))
        except (ValueError, cv2.error) as error:
            failures.append(dict(detection=index, error=str(error)))
            if color_reader is None:
                continue
            output.update(text="", ocr_error=str(error))
        if color_reader is not None:
            try:
                output.update(color_reader.predict(crop))
            except (ValueError, cv2.error) as error:
                output.update(color="unknown", color_error=str(error))
        outputs.append(output)
    return raw, outputs, failures
