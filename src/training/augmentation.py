"""Single-draw photometric augmentation on the native grid; no hue rotation."""

import random

import numpy as np


def augment(rgb, seed, policy):
    rng = random.Random(seed)
    original = rgb.astype(np.float32) / 255
    params = {
        k: rng.uniform(*policy[k]) for k in ["brightness", "exposure_ev", "contrast", "saturation"]
    }
    gain = np.array([rng.uniform(*policy["white_balance"]) for _ in range(3)], dtype=np.float32)
    gain /= gain.mean()
    image = original * gain * params["brightness"] * 2 ** params["exposure_ev"]
    image = (image - 0.5) * params["contrast"] + 0.5
    gray = image @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    image = gray[..., None] + params["saturation"] * (image - gray[..., None])
    # Clamp only to representable RGB values; never reject or redraw a candidate.
    candidate = np.clip(image, 0, 1)
    return np.round(candidate * 255).astype(np.uint8), dict(
        **params,
        white_balance=gain.tolist(),
        attempts=1,
        identity_fallback=False,
        input_resize=False,
    )
