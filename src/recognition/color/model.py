"""Tiny randomly initialized color CNN, independent of layout and OCR.

RGB input pixels are never resized. Internal convolution stride is H8/W8.
Masked global averages exclude padding. Raw RGB means/std preserve absolute color,
including white/black brightness, without per-image standardization or binarization.
"""

import torch
from torch import nn

ARCHITECTURE = "native-plate-color-cnn-v1"
CLASSES = ("blue", "green", "yellow")
# Historical checkpoints must declare their original output order explicitly.
SUPPORTED_CLASSES = (*CLASSES, "white", "black")
STRIDE_HW = (8, 8)


def valid_mask(sizes, height, width):
    y = torch.arange(height, device=sizes.device)[None, :, None]
    x = torch.arange(width, device=sizes.device)[None, None, :]
    return ((y < sizes[:, 1, None, None]) & (x < sizes[:, 0, None, None]))[:, None]


def masked_color_statistics(images, mask):
    """Six features: RGB means then RGB stds; padding cannot alter statistics."""
    values = images.masked_fill(~mask, 0)
    count = mask.sum((2, 3)).clamp_min(1)
    mean = values.sum((2, 3)) / count
    variance = (values.square().sum((2, 3)) / count - mean.square()).clamp_min(0)
    return torch.cat((mean, (variance + 1e-6).sqrt()), dim=1)


class PlateColorCNN(nn.Module):
    """Color logits from native Bx3xHxW RGB in [-1,1], sizes Bx2 (width,height).

    No OCR text, layout prediction or plate-format rules enter this network.
    No weights are bundled; prediction quality requires supervised training.
    """

    architecture = ARCHITECTURE
    classes = CLASSES
    stride_hw = STRIDE_HW

    def __init__(self, dropout=0.1, *, classes=CLASSES):
        super().__init__()
        self.classes = tuple(classes)
        if (
            not self.classes
            or len(set(self.classes)) != len(self.classes)
            or any(c not in SUPPORTED_CLASSES for c in self.classes)
        ):
            raise ValueError("Expected unique supported color names")
        self.blocks = nn.ModuleList()
        previous = 3
        for channels in (8, 16, 24):
            self.blocks.append(
                nn.Sequential(nn.Conv2d(previous, channels, 3, stride=2, padding=1), nn.GELU())
            )
            previous = channels
        self.head = nn.Sequential(
            nn.Linear(24 + 6, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, len(self.classes))
        )

    def forward(self, images, sizes):
        if (
            images.ndim != 4
            or images.shape[0] < 1
            or images.shape[1] != 3
            or min(images.shape[2:]) < 1
            or not images.is_floating_point()
        ):
            raise ValueError("Expected nonempty floating Bx3xHxW RGB images")
        if sizes.shape != (len(images), 2) or sizes.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected integer Bx2 valid (width,height)")
        sizes = sizes.to(images.device)
        bounds = sizes.new_tensor([images.shape[3], images.shape[2]])
        if (sizes < 1).any() or (sizes > bounds).any():
            raise ValueError("Valid dimensions must fit padded images")
        mask = valid_mask(sizes, *images.shape[2:])
        stats = masked_color_statistics(images, mask)
        features = images.masked_fill(~mask, 0)
        for block in self.blocks:
            features = block(features)
            sizes = (sizes + 1) // 2
            mask = valid_mask(sizes, *features.shape[2:])
            features = features.masked_fill(~mask, 0)
        pooled = features.sum((2, 3)) / mask.sum((2, 3)).clamp_min(1)
        return self.head(torch.cat((pooled, stats), dim=1))
