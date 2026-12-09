"""Explicit RGB uint8 native crops -> normalized, stride-padded color batch."""

from dataclasses import dataclass

import numpy as np
import torch

from .model import STRIDE_HW


@dataclass(frozen=True)
class NativeColorBatch:
    images: torch.Tensor
    sizes: torch.Tensor
    dimensions: tuple[dict, ...]


def collate_rgb(crops) -> NativeColorBatch:
    """RGB only; caller explicitly converts OpenCV BGR. No resize/HSV/white balance.

    Normalization is a fixed affine map, preserving relative and absolute RGB values.
    source_crop_dimensions describes the supplied crop, not its upstream scene.
    """
    if not crops:
        raise ValueError("At least one RGB crop is required")
    for crop in crops:
        if (
            not isinstance(crop, np.ndarray)
            or crop.dtype != np.uint8
            or crop.ndim != 3
            or crop.shape[2] != 3
            or min(crop.shape[:2]) < 1
        ):
            raise ValueError("Expected nonempty RGB uint8 HxWx3 arrays")
    sh, sw = STRIDE_HW
    height = (max(c.shape[0] for c in crops) + sh - 1) // sh * sh
    width = (max(c.shape[1] for c in crops) + sw - 1) // sw * sw
    images = torch.zeros(len(crops), 3, height, width)
    sizes, dimensions = [], []
    for i, crop in enumerate(crops):
        h, w = crop.shape[:2]
        values = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).float()
        images[i, :, :h, :w] = values / 127.5 - 1
        sizes.append([w, h])
        dimensions.append(
            dict(
                source_crop_dimensions=[w, h],
                crop_dimensions=[w, h],
                valid_content_dimensions=[w, h],
                model_input_dimensions=[width, height],
                valid_content_bbox=[0, 0, w, h],
                input_resize=False,
            )
        )
    return NativeColorBatch(images, torch.tensor(sizes, dtype=torch.long), tuple(dimensions))
