"""CPU FP32 batch1 detector execution with bounded reusable input buffers."""

import math
import os
import time
from collections import OrderedDict

import numpy as np
import torch

from plate_recognition.detection.predictions import prediction_arrays
from plate_recognition.detection.resolution import resize_scene


def configure_threads(device="cpu", threads=None):
    """Shared inference thread policy; explicit positive overrides remain supported."""
    if threads is None:
        threads = (
            max(1, min(8, (os.cpu_count() or 2) // 2)) if torch.device(device).type == "cpu" else 1
        )
    if type(threads) is not int or threads < 1:
        raise ValueError("threads必须是正整数")
    torch.set_num_threads(threads)
    return threads


class CPUPredictor:
    """Serialized batch1 inference; retain each image's exact content and canvas dimensions."""

    def __init__(self, model, validator):
        self.model, self.validator = model, validator
        self.memory_format = torch.channels_last
        self.buffers = OrderedDict()
        self.reset_timings()

    def reset_timings(self):
        self.calls = 0
        self.timings = dict(preprocess=0.0, network=0.0, postprocess=0.0)

    def prepare(self, bgr):
        if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("CPU inference requires one BGR image (batch1)")
        image = resize_scene(bgr, 960)
        height, width = image.shape[:2]
        shape = (1, 3, math.ceil(height / 32) * 32, math.ceil(width / 32) * 32)
        tensor = self.buffers.pop(shape, None)
        if tensor is None:
            tensor = torch.empty(
                shape, dtype=torch.float32, device="cpu", memory_format=self.memory_format
            )
        self.buffers[shape] = tensor
        while len(self.buffers) > 2:
            self.buffers.popitem(last=False)
        # Copy strided BGR uint8 directly into RGB NCHW float storage, then use
        # the original FP32 division. No HWC padding or temporary uint8/float tensor.
        tensor.fill_(114)
        tensor.numpy()[0, :, :height, :width] = image.transpose(2, 0, 1)[::-1]
        tensor.div_(255)
        return tensor, (width, height)

    @torch.inference_mode()
    def __call__(self, bgr):
        started = time.perf_counter()
        tensor, (tw, th) = self.prepare(bgr)
        prepared = time.perf_counter()
        output = self.model(tensor)
        forwarded = time.perf_counter()
        arrays = prediction_arrays(self.validator.postprocess(output))
        if len(arrays) != 1:
            raise ValueError("CPU inference requires one detector output (batch1)")
        boxes, points, scores = arrays[0]
        height, width = bgr.shape[:2]
        boxes /= np.asarray([tw / width, th / height, tw / width, th / height])
        points[..., :2] /= np.asarray([tw / width, th / height])
        if not all(np.isfinite(value).all() for value in (boxes, points, scores)):
            raise ValueError("Nonfinite detector output")
        results = [
            dict(bbox=box.tolist(), quad=quad[:, :2].tolist(), score=float(score))
            for box, quad, score in zip(boxes, points, scores, strict=True)
        ]
        finished = time.perf_counter()
        self.calls += 1
        self.timings["preprocess"] += prepared - started
        self.timings["network"] += forwarded - prepared
        self.timings["postprocess"] += finished - forwarded
        return results
