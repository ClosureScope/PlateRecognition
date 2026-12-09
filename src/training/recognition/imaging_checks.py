"""Color and contrast diagnostics shared by the current synthetic augmentation."""

import numpy as np
from PIL import Image, ImageEnhance

# Current color jitter bounds; parameter values and RNG call order are unchanged.
BOUNDS = dict(
    saturation=[0.50, 1.55],
    rgb_gain=[0.88, 1.12],
    hue_degrees={"blue": 24, "green": 24, "yellow": 12},
)


def color_jitter(image, color, rng):
    maximum = BOUNDS["hue_degrees"][color]
    hue = rng.choice([-1, 1]) * rng.uniform(maximum * 0.5, maximum) if maximum else 0
    saturation = rng.uniform(*BOUNDS["saturation"])
    if abs(saturation - 1) < 0.2:
        saturation = rng.choice([0.65, 1.4])
    gain_bounds = BOUNDS["rgb_gain"]
    gains = [rng.uniform(*gain_bounds) for _ in range(3)]
    hsv = np.array(image.convert("HSV"))
    hsv[..., 0] = (hsv[..., 0].astype(int) + round(hue * 255 / 360)) % 256
    output = Image.fromarray(hsv, mode="HSV").convert("RGB")
    output = ImageEnhance.Color(output).enhance(saturation)
    a = np.asarray(output, dtype=float) * gains
    output = Image.fromarray(np.clip(a, 0, 255).round().astype("uint8"))
    return output, dict(
        factor="color",
        hue_degrees=hue,
        saturation=saturation,
        rgb_gain=gains,
        white_policy=None,
    )


def contrast_guard(original, candidate, geometry):
    """Check ink/background luminance separation per cell; human readability still required."""
    a = np.asarray(original, dtype=float)
    b = np.asarray(candidate, dtype=float)
    a = a @ np.array([0.299, 0.587, 0.114])
    b = b @ np.array([0.299, 0.587, 0.114])
    ratios = []
    for glyph in geometry["glyphs"]:
        q = np.asarray(glyph["quad"], dtype=int)
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        before, after = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
        low, high = np.percentile(before, [15, 85])
        if high - low < 35:
            continue
        dark, bright = before <= low, before >= high
        difference = abs(float(np.median(after[bright]) - np.median(after[dark])))
        base = abs(float(np.median(before[bright]) - np.median(before[dark])))
        ratios.append(difference / max(base, 1))
    minimum = min(ratios) if ratios else 0
    return dict(
        passed=bool(ratios) and minimum >= 0.48,
        minimum_cell_contrast_ratio=minimum,
        checked_glyphs=len(ratios),
        limitation="Pixel contrast diagnostic, not OCR/readability proof",
    )
