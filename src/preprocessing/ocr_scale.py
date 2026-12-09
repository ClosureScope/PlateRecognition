"""Versioned OCR scale policy, applied after native rectification and before padding."""

import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/ocr-input-policy.json"
NATIVE_PHASES = frozenset({"train", "val", "validation"})
RESCALE_PHASES = frozenset({"test", "inference"})


def load_policy(phase, config_path=None):
    """Freeze config identity and effective phase before inference/resume begins."""
    if phase not in NATIVE_PHASES | RESCALE_PHASES:
        raise ValueError(f"Unknown OCR input phase: {phase}")
    content = Path(config_path or DEFAULT_CONFIG).read_bytes()
    config = json.loads(content)
    if config["schema"] != "svtr-input-policy-v1":
        raise ValueError("Unsupported OCR input policy schema")
    if (
        set(config["native_phases"]) != NATIVE_PHASES
        or set(config["rescale_phases"]) != RESCALE_PHASES
    ):
        raise ValueError("TRAIN/VAL must stay native; only TEST/inference rescale")
    lower, upper = config["height_bounds"]["lower"], config["height_bounds"]["upper"]
    if type(lower) is not int or type(upper) is not int or not 1 < lower <= upper:
        raise ValueError("OCR height bounds must be positive ordered integers")
    if (
        config["upsample_interpolation"] != "INTER_CUBIC"
        or config["downsample_interpolation"] != "INTER_AREA"
    ):
        raise ValueError("Expected cubic upsampling and area downsampling")
    return dict(
        name=config["name"],
        phase=phase,
        rescale=phase in RESCALE_PHASES,
        lower_height=lower,
        upper_height=upper,
        upsample_interpolation="INTER_CUBIC",
        downsample_interpolation="INTER_AREA",
        config_sha256=hashlib.sha256(content).hexdigest(),
        basis=config["basis"],
    )


def prepare_ocr_input(rgb, policy):
    """Return content pixels plus metadata; retain native pixels for no-op phases."""
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB crop")
    height, width = rgb.shape[:2]
    if min(width, height) < 1:
        raise ValueError("OCR crop must be nonempty")
    target_height = height
    action, interpolation = "none", None
    if policy["rescale"]:
        if height < policy["lower_height"]:
            target_height = policy["lower_height"]
            action, interpolation = "upsample", "INTER_CUBIC"
        elif height > policy["upper_height"]:
            target_height = policy["upper_height"]
            action, interpolation = "downsample", "INTER_AREA"
    target_width = width
    if target_height != height:
        target_width = max(1, math.ceil(width * target_height / height))
        rgb = cv2.resize(
            rgb, (target_width, target_height), interpolation=getattr(cv2, interpolation)
        )
    return rgb, dict(
        policy=policy["name"],
        phase=policy["phase"],
        policy_config_sha256=policy["config_sha256"],
        action=action,
        source_crop_dimensions=[width, height],
        valid_content_dimensions=[target_width, target_height],
        scale_xy=[target_width / width, target_height / height],
        interpolation=interpolation,
        resampled=action != "none",
    )
