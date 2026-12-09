"""Current combined synthetic imaging; all operations retain the native pixel grid."""

import io
import random

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .imaging_checks import color_jitter, contrast_guard

POLICY = "combined-imaging-review-v4-lower-blur"
BOUNDS = dict(
    brightness=[0.80, 1.25],
    contrast=[0.78, 1.35],
    gamma=[0.78, 1.25],
    gaussian_sigma=[0.6, 1.2],
    motion_length=[3, 5],
    noise_std=[4, 9],
    jpeg=[55, 85],
    shadow=[0.15, 0.35],
    reflection=[0.06, 0.16],
)


def motion_blur(image, length, angle):
    """Odd symmetric PSF: simulated camera motion, no crop/translation or grid resize."""
    radius = (length - 1) / 2
    kernel = np.zeros((length, length), dtype=np.float32)
    cx = cy = (length - 1) // 2
    dx, dy = np.cos(angle) * radius, np.sin(angle) * radius
    cv2.line(kernel, (round(cx - dx), round(cy - dy)), (round(cx + dx), round(cy + dy)), 1.0, 1)
    kernel /= kernel.sum()
    a = cv2.filter2D(np.asarray(image), -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    return Image.fromarray(a)


def diagnostics(candidate, original, color, geometry):
    """Color checking is removed; retain nonblocking contrast diagnostics only."""
    disabled = dict(
        enabled=False,
        available=False,
        passed=None,
        reason="Color checking removed by user decision",
    )
    return disabled, contrast_guard(original, candidate, geometry)


def apply(image, color, geometry, seed):
    if image.mode != "RGB" or color not in ("blue", "green", "yellow"):
        raise ValueError("Current imaging requires a blue/green/yellow RGB crop")
    if len(geometry["row_boxes"]) != 1:
        raise ValueError("Current imaging requires a single-row crop")
    bounds = BOUNDS
    rng = random.Random(seed)
    rejected = []
    output, color_op = color_jitter(image, color, rng)
    operations = [color_op]
    brightness = rng.uniform(*bounds["brightness"])
    contrast = rng.uniform(*bounds["contrast"])
    gamma = rng.uniform(*bounds["gamma"])
    output = ImageEnhance.Brightness(output).enhance(brightness)
    output = ImageEnhance.Contrast(output).enhance(contrast)
    a = np.asarray(output, dtype=float)
    a = 255 * (a / 255) ** gamma
    operations.extend(
        [
            dict(factor="brightness", value=brightness),
            dict(factor="contrast", value=contrast),
            dict(factor="gamma", value=gamma),
        ]
    )
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    angle = rng.uniform(0, 2 * np.pi)
    ramp = xx / max(1, w - 1) * np.cos(angle) + yy / max(1, h - 1) * np.sin(angle)
    ramp = (ramp - ramp.min()) / max(float(np.ptp(ramp)), 1e-6)
    shadow = rng.uniform(*bounds["shadow"])
    a *= (1 - shadow * (0.5 + 0.5 * np.tanh((ramp - 0.5) * 6)))[..., None]
    reflection = rng.uniform(*bounds["reflection"])
    center = rng.uniform(0.2, 0.8)
    alpha = (reflection * np.exp(-(((ramp - center) / 0.22) ** 2)))[..., None]
    a = a * (1 - alpha) + 255 * alpha
    operations.extend(
        [
            dict(factor="shadow", strength=shadow, angle=angle),
            dict(factor="reflection", strength=reflection, center=center),
        ]
    )
    output = Image.fromarray(np.clip(a, 0, 255).round().astype("uint8"))
    # Compare two substantially stronger blur families; no geometric jitter.
    if rng.random() < 0.65:
        sigma = rng.uniform(*bounds["gaussian_sigma"])
        output = output.filter(ImageFilter.GaussianBlur(sigma))
        operations.append(dict(factor="gaussian_blur", sigma_px=sigma))
    else:
        lo, hi = bounds["motion_length"]
        length = rng.choice(list(range(lo, hi + 1, 2)))
        angle = rng.uniform(0, np.pi)
        output = motion_blur(output, length, angle)
        operations.append(
            dict(factor="motion_blur", length_px=length, angle_degrees=float(np.degrees(angle)))
        )
    std = rng.uniform(*bounds["noise_std"])
    noise_seed = rng.getrandbits(64)
    a = np.asarray(output, dtype=float)
    a += np.random.default_rng(noise_seed).normal(0, std, a.shape)
    output = Image.fromarray(np.clip(a, 0, 255).round().astype("uint8"))
    quality = rng.randint(*bounds["jpeg"])
    buffer = io.BytesIO()
    output.save(buffer, format="JPEG", quality=quality, subsampling=2)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        output = decoded.convert("RGB")
    operations.extend(
        [
            dict(factor="noise", std_uint8=std, seed=noise_seed),
            dict(factor="jpeg", quality=quality),
        ]
    )
    check, detail = diagnostics(output, image, color, geometry)
    result = dict(operations=operations, color_check=check, contrast_diagnostic=detail)
    return output, dict(
        policy=POLICY,
        tier="strong",
        seed=seed,
        **result,
        rejected_attempts=rejected,
        diagnostics_only=True,
        sampling_revision="diagnostic-only-1",
        input_resize=False,
        geometry_changed=False,
        human_readability_review_required=True,
        readability_flag="inspect_blur"
        if not detail["passed"]
        else "contrast_passed_not_ocr_proof",
    )


def replay(image, operations):
    """Replay recorded imaging factors exactly, enabling controlled blur-only comparisons."""
    output = image.copy()
    for operation in operations:
        factor = operation["factor"]
        if factor == "color":
            if "saturation" in operation:
                hsv = np.array(output.convert("HSV"))
                shift = round(operation["hue_degrees"] * 255 / 360)
                hsv[..., 0] = (hsv[..., 0].astype(int) + shift) % 256
                output = Image.fromarray(hsv, mode="HSV").convert("RGB")
                output = ImageEnhance.Color(output).enhance(operation["saturation"])
            a = np.asarray(output, dtype=float) * operation["rgb_gain"]
            output = Image.fromarray(np.clip(a, 0, 255).round().astype("uint8"))
        elif factor == "brightness":
            output = ImageEnhance.Brightness(output).enhance(operation["value"])
        elif factor == "contrast":
            output = ImageEnhance.Contrast(output).enhance(operation["value"])
        elif factor == "gamma":
            a = 255 * (np.asarray(output, dtype=float) / 255) ** operation["value"]
        elif factor == "shadow":
            h, w = a.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            ramp = xx / max(1, w - 1) * np.cos(operation["angle"]) + yy / max(1, h - 1) * np.sin(
                operation["angle"]
            )
            ramp = (ramp - ramp.min()) / max(float(np.ptp(ramp)), 1e-6)
            a *= (1 - operation["strength"] * (0.5 + 0.5 * np.tanh((ramp - 0.5) * 6)))[..., None]
        elif factor == "reflection":
            alpha = (operation["strength"] * np.exp(-(((ramp - operation["center"]) / 0.22) ** 2)))[
                ..., None
            ]
            a = a * (1 - alpha) + 255 * alpha
            output = Image.fromarray(np.clip(a, 0, 255).round().astype("uint8"))
        elif factor == "gaussian_blur":
            output = output.filter(ImageFilter.GaussianBlur(operation["sigma_px"]))
        elif factor == "motion_blur":
            output = motion_blur(
                output, operation["length_px"], np.radians(operation["angle_degrees"])
            )
        elif factor == "noise":
            a = np.asarray(output, dtype=float)
            a += np.random.default_rng(operation["seed"]).normal(0, operation["std_uint8"], a.shape)
            output = Image.fromarray(np.clip(a, 0, 255).round().astype("uint8"))
        elif factor == "jpeg":
            buffer = io.BytesIO()
            output.save(buffer, format="JPEG", quality=operation["quality"], subsampling=2)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                output = decoded.convert("RGB")
        else:
            raise ValueError(f"Unknown recorded imaging factor: {factor}")
    return output
