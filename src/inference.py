"""Reusable trained YOLO/Color/SVTR inference; no datasets or training jobs required."""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from plate_recognition.paths import PROJECT
from plate_recognition.pipeline.runtime import NativeDetector, SVTRReader, recognize_scene
from plate_recognition.preprocessing.ocr_scale import load_policy
from plate_recognition.preprocessing.predicted_crop import POLICY as CROP_POLICY
from plate_recognition.recognition.color.runtime import ColorReader


def application_cache():
    root = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME")
    return (Path(root) if root else Path.home() / ".cache") / "PlateRecognition"


def load_image(path):
    """Read stored raster orientation, including Unicode filenames on Windows."""
    content = Path(path).read_bytes()
    image = cv2.imdecode(
        np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    )
    if image is None:
        raise ValueError("无法读取图片：" + str(path))
    return image


class PlateRecognizer:
    """Load once, recognize many BGR images through the frozen production pipeline.

    Calls are serialized because the detector owns framework validator state.
    Cancellation is cooperative at image boundaries; no partial result is returned.
    """

    def __init__(
        self,
        *,
        device="cpu",
        precision="fp32",
        assets=None,
        cache_dir=None,
        threads=None,
    ):
        if isinstance(assets, dict):
            entries = assets
        else:
            manifest = Path(assets) if assets else PROJECT / "configs/assets.json"
            entries = json.loads(manifest.read_text(encoding="utf-8"))
        self.assets = {}
        self.device, self.precision = device, precision
        self._lock = threading.Lock()
        weights = {}
        for name in ("yolo", "svtr", "color"):
            entry = entries[name]
            path = Path(entry["path"])
            path = path if path.is_absolute() else PROJECT / path
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != entry["sha256"]:
                raise ValueError("模型权重SHA256不匹配：" + name)
            weights[name] = path
            self.assets[name] = dict(sha256=digest, selected_epoch=entry["selected_epoch"])
        self.detector = NativeDetector(
            weights["yolo"],
            device,
            precision,
            cache_dir=cache_dir or application_cache(),
            threads=threads,
        )
        self.execution = self.detector.execution
        self.reader = SVTRReader(weights["svtr"], device, phase="inference")
        self.color_reader = ColorReader(weights["color"], device, phase="inference")

    def recognize(self, bgr, *, cancelled=lambda: False):
        if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3:
            raise ValueError("输入须为uint8 BGR图片")
        if bgr.shape[2] != 3 or min(bgr.shape[:2]) < 1:
            raise ValueError("输入须为非空三通道BGR图片")
        with self._lock:
            if cancelled():
                raise InterruptedError("识别已取消")
            started = time.perf_counter()
            raw, plates, failures = recognize_scene(
                bgr, self.detector, self.reader, self.color_reader
            )
            if cancelled():
                raise InterruptedError("识别已取消")
            return dict(
                schema="plate-recognition-inference-1",
                source_dimensions=[bgr.shape[1], bgr.shape[0]],
                raw_detections=raw,
                prediction_crop_policy=CROP_POLICY,
                detector_input_policy=self.detector.input_policy,
                detector_input=self.detector.last_input,
                predictions=plates,
                failures=failures,
                elapsed_seconds=time.perf_counter() - started,
                assets=self.assets,
                device=self.device,
                precision=self.precision,
                execution=self.execution,
                ocr_input_policy=load_policy("inference"),
                color_input_policy=load_policy("inference"),
            )

    def recognize_file(self, path, **kwargs):
        result = self.recognize(load_image(path), **kwargs)
        return dict(result, source_name=Path(path).name)


def create_desktop_recognizer():
    """Desktop and packaged CLI use the shared optimized CPU defaults."""
    return PlateRecognizer()


def save_result(result, path):
    """Export a fresh JSON result without overwriting an existing file."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
