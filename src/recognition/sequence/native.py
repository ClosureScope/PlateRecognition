"""Final native RGB SVTR; inputs retain their original sampling scale.

Inputs are padded, never resized. CNN strides H4/W4. Native SVTR adaptation:
64/128/256, depths3/6/3, six window mixers then six axial global mixers,
two H1/W1 merges (total H8/W4). Axial mixing replaces dense spatial attention
to bound memory at native resolution; this is not the original SVTR-Tiny.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

# Ordinary plate scope: digits, letters excluding I/O, and 31 province symbols.
# Index 0 is CTC blank; character indices follow this order starting at 1.
ORDINARY_VOCABULARY = tuple(
    sorted(
        "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ云京冀吉宁川新晋桂沪津浙渝湘琼甘皖粤苏蒙藏豫贵赣辽鄂闽陕青鲁黑"
    )
)
ORDINARY_CTC_CLASSES = len(ORDINARY_VOCABULARY) + 1


def mask_grid(sizes, height, width):
    return (torch.arange(height, device=sizes.device)[None, :, None] < sizes[:, 1, None, None]) & (
        torch.arange(width, device=sizes.device)[None, None, :] < sizes[:, 0, None, None]
    )


class PixelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, values):
        return self.norm(values.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class NativeBackbone(nn.Module):
    def __init__(self, last=192, strides=((2, 2), (2, 2), (1, 1), (1, 1))):
        super().__init__()
        self.layers = nn.ModuleList()
        previous = 3
        for channels, stride in zip((32, 64, 96, last), strides, strict=True):
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(previous, channels, 3, stride=stride, padding=1, bias=False),
                    PixelNorm(channels),
                    nn.GELU(),
                )
            )
            previous = channels

    def forward(self, images, sizes):
        for layer in self.layers:
            images = layer(images)
            stride = torch.tensor(layer[0].stride[::-1], device=sizes.device)
            sizes = (sizes + stride - 1) // stride
            images = images * mask_grid(sizes, *images.shape[2:])[:, None]
        return images, sizes


def height_pool(features, sizes):
    return features.sum(2).transpose(1, 2) / sizes[:, 1, None, None].clamp_min(1)


def position(count, channels, device, dtype):
    frequency = torch.exp(
        torch.arange(0, channels, 2, device=device).float() * (-math.log(10000) / channels)
    )
    phase = torch.arange(count, device=device).float()[:, None] * frequency
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2).to(dtype)


class Mixer(nn.Module):
    def __init__(self, channels, heads, local):
        super().__init__()
        self.local = local
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(channels * 4, channels),
        )

    def attend(self, values, valid):
        # Give empty padding windows one zero key; outputs are masked afterwards.
        safe = valid.clone()
        safe[:, 0] |= ~safe.any(1)
        values = self.norm(values)
        return (
            self.attention(values, values, values, key_padding_mask=~safe, need_weights=False)[0]
            * valid[:, :, None]
        )

    def forward(self, grid, valid):
        batch, height, width, channels = grid.shape
        if self.local:
            ph, pw = (-height) % 4, (-width) % 8
            padded = F.pad(grid, (0, 0, 0, pw, 0, ph))
            flags = F.pad(valid, (0, pw, 0, ph))
            h, w = height + ph, width + pw
            windows = (
                padded.reshape(batch, h // 4, 4, w // 8, 8, channels)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(-1, 32, channels)
            )
            masks = (
                flags.reshape(batch, h // 4, 4, w // 8, 8).permute(0, 1, 3, 2, 4).reshape(-1, 32)
            )
            mixed = (
                self.attend(windows, masks)
                .reshape(batch, h // 4, w // 8, 4, 8, channels)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(batch, h, w, channels)[:, :height, :width]
            )
            grid = grid + mixed
        else:
            grid = grid + self.attend(
                grid.reshape(-1, width, channels), valid.reshape(-1, width)
            ).reshape_as(grid)
            columns = grid.transpose(1, 2).reshape(-1, height, channels)
            mixed = self.attend(columns, valid.transpose(1, 2).reshape(-1, height))
            grid = grid + mixed.reshape(batch, width, height, channels).transpose(1, 2)
        return (grid + self.mlp(self.norm_mlp(grid))) * valid[:, :, :, None]


class NativeSVTR(nn.Module):
    def __init__(self, classes=ORDINARY_CTC_CLASSES):
        super().__init__()
        self.backbone = NativeBackbone(64, strides=((2, 2), (2, 2), (2, 1), (1, 1)))
        self.stages, self.merges = nn.ModuleList(), nn.ModuleList()
        index = 0
        for channels, heads, depth in [(64, 2, 3), (128, 4, 6), (256, 8, 3)]:
            blocks = nn.ModuleList()
            for _ in range(depth):
                blocks.append(Mixer(channels, heads, index < 6))
                index += 1
            self.stages.append(blocks)
            if channels < 256:
                self.merges.append(
                    nn.Sequential(
                        nn.Conv2d(channels, channels * 2, 3, stride=(1, 1), padding=1, bias=False),
                        PixelNorm(channels * 2),
                    )
                )
        self.head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 192),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(192, classes),
        )

    def forward(self, images, sizes):
        features, sizes = self.backbone(images, sizes)
        for stage, blocks in enumerate(self.stages):
            grid = features.permute(0, 2, 3, 1)
            valid = mask_grid(sizes, *features.shape[2:])
            channels = grid.shape[-1]
            grid = (
                grid
                + position(grid.shape[1], channels, grid.device, grid.dtype)[None, :, None]
                + position(grid.shape[2], channels, grid.device, grid.dtype)[None, None]
            )
            grid = grid * valid[:, :, :, None]
            for block in blocks:
                if self.training and getattr(self, "gradient_checkpointing", False):
                    from torch.utils.checkpoint import checkpoint

                    grid = checkpoint(block, grid, valid, use_reentrant=False)
                else:
                    grid = block(grid, valid)
            features = grid.permute(0, 3, 1, 2)
            if stage < 2:
                features = self.merges[stage](features)
                stride = torch.tensor(self.merges[stage][0].stride[::-1], device=sizes.device)
                sizes = (sizes + stride - 1) // stride
                features = features * mask_grid(sizes, *features.shape[2:])[:, None]
        return self.head(height_pool(features, sizes)).float().log_softmax(-1).transpose(
            0, 1
        ), sizes[:, 0]


def build_native(architecture, classes=ORDINARY_CTC_CLASSES):
    if architecture != "svtr":
        raise ValueError("Only svtr is supported in the final core")
    return NativeSVTR(classes)
