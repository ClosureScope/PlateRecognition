"""Clean single-row OCR rendering on current TRAIN-derived native grids."""

import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from plate_recognition.training.synthesis.glyph_atlas import (
    checked_mask,
    glyph_record,
    validate_atlas,
)

PALETTES = {
    "blue": ((25, 65, 165), (250, 250, 245)),
    "green": ((218, 242, 207), (18, 23, 20)),
    "yellow": ((240, 196, 35), (20, 23, 25)),
}


class Renderer:
    def __init__(self, fonts, grids):
        from plate_recognition.paths import transform

        fonts = transform(fonts, expand=True)
        self.grids = grids
        self.atlas = {**fonts["selected_atlas"], "atlas_family": "140"}
        self.glyph = lru_cache(maxsize=2048)(self.glyph)
        validate_atlas(self.atlas)

    def glyph(self, character, width, height):
        record = {**glyph_record(self.atlas, character), "kind": "selected E atlas"}
        source = Path(self.atlas["path"]).parent / record["path"]
        mask = checked_mask(str(source), record["sha256"])
        record.update(
            source_dimensions=list(mask.size),
            synthesis_dimensions=[width, height],
            synthesis_scale_xy=[width / mask.width, height / mask.height],
            synthesis_resampling="LANCZOS; glyph template only, not completed plate",
        )
        return mask.resize((width, height), Image.Resampling.LANCZOS), record

    def render(self, item, seed):
        rows, text, color = item["rows"], item["text"], item["color"]
        if len(rows) != 1 or set(text) & set("IO"):
            raise ValueError("Unsupported row layout or I/O")
        rng = random.Random(seed)
        if color not in PALETTES:
            raise ValueError("Current OCR synthesis supports blue/green/yellow only")
        bg, fg = PALETTES[color]
        cells, dots = [], []
        # Equal Chinese/Latin ink height, variable native canvas follows 2..8 chars.
        w, h, gap, margin = 180, 360, rng.choice([40, 48, 56]), rng.choice([60, 72, 84])
        separator_after = item.get("separator_after_characters", 2)
        dot_gap = 96 if 0 < separator_after < len(text) else 0
        width, height = 2 * margin + len(text) * w + (len(text) - 1) * gap + dot_gap, 560
        for i, c in enumerate(text):
            x = margin + i * (w + gap) + (dot_gap if i >= separator_after else 0)
            cells.append((c, x, 100, w, h, 0))
        if dot_gap:
            dots.append(
                (
                    margin
                    + separator_after * w
                    + (separator_after - 1) * gap
                    + (gap + dot_gap) // 2,
                    280,
                    20,
                )
            )
        boxes = [[0, 0, width, height]]
        design_width, design_height = width, height
        sampling = None
        width, height, sampling = self.grids.sample(item, seed)
        sx, sy = width / design_width, height / design_height
        # Only geometric coordinates are mapped. No large raster plate is made.
        cells = [
            (
                char,
                round(x * sx),
                round(y * sy),
                max(1, round((x + w) * sx) - round(x * sx)),
                max(1, round((y + h) * sy) - round(y * sy)),
                row,
            )
            for char, x, y, w, h, row in cells
        ]
        dots = [(round(x * sx), round(y * sy), max(1, round(r * min(sx, sy)))) for x, y, r in dots]
        boxes = [[0, 0, width, height]]
        pixels = np.empty((height, width, 3), dtype=np.uint8)
        if color == "green":
            bottom = np.array((65, 188, 83))
            weight = np.linspace(0, 1, height)[:, None, None]
            pixels[:] = np.array(bg) * (1 - weight) + bottom * weight
        else:
            pixels[:] = bg
        image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image)
        inset_x, inset_y = max(1, round(12 * sx)), max(1, round(12 * sy))
        draw.rounded_rectangle(
            (inset_x, inset_y, width - inset_x - 1, height - inset_y - 1),
            radius=max(1, round(28 * min(sx, sy))),
            width=max(1, round(5 * min(sx, sy))),
            outline=fg,
        )
        glyphs = []
        for i, (char, x, y, w, h, row) in enumerate(cells):
            mask, source = self.glyph(char, w, h)
            if not (0 <= x < x + w <= width and boxes[row][1] <= y < y + h <= boxes[row][3]):
                raise ValueError("Glyph crosses canvas or row cut")
            image.paste(fg, (x, y), mask)
            glyphs.append(
                dict(
                    index=i,
                    character=char,
                    row=row,
                    quad=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                    font=source,
                )
            )
        for cx, cy, radius in dots:
            ImageDraw.Draw(image).ellipse(
                (cx - radius, cy - radius, cx + radius, cy + radius), fill=fg
            )
        # Check actual final separator patch against background outside its disk.
        for cx, cy, radius in dots:
            a = np.asarray(image, dtype=float)
            delta = abs(a[cy, cx].mean() - a[cy + 2 * radius, cx].mean())
            if delta < 70:
                raise ValueError("Expected separator is not visible")
        metadata = dict(
            glyphs=glyphs,
            layout_randomization=True,
            row_boxes=boxes,
            separator_centers=dots,
            separator_expected=bool(dots),
            separator_after_characters=(
                item.get("separator_after_characters", 2) if dots else None
            ),
            cut_ratio=None,
            geometry="single-row-synthesis",
            degradation={
                "policy": "clean",
                "brightness": 1.0,
                "blur_sigma": 0,
                "input_resize": False,
                "geometry_changed": False,
            },
        )
        if sampling:
            metadata["synthesis_sampling"] = sampling
        return image, metadata
