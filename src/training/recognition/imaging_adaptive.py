"""Native-size-aware combined strong imaging; tiny plates receive weaker degradation."""

import copy

from .imaging_combined import apply as combined_apply
from .imaging_combined import diagnostics, replay

POLICY = "combined-imaging-size-aware-v5"


def size_strength(size):
    """47x27 or smaller short-detail scale <=25%; full strength at94x54 or larger."""
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError("Native dimensions must be positive")
    ratio = min(width / 47, height / 27)
    if ratio <= 1:
        return 0.10 + 0.15 * ratio
    transition = min(1.0, ratio - 1)
    smooth = transition * transition * (3 - 2 * transition)
    return 0.25 + 0.75 * smooth


def attenuate(operations, size):
    factor = size_strength(size)
    if not 0 <= factor <= 1:
        raise ValueError("Strength must be in [0,1]")
    adjusted = copy.deepcopy(operations)
    for op in adjusted:
        kind = op["factor"]
        if kind == "color":
            op["hue_degrees"] *= factor
            if "saturation" in op:
                op["saturation"] = 1 + (op["saturation"] - 1) * factor
            op["rgb_gain"] = [1 + (gain - 1) * factor for gain in op["rgb_gain"]]
        elif kind in ["brightness", "contrast", "gamma"]:
            op["value"] = 1 + (op["value"] - 1) * factor
        elif kind in ["shadow", "reflection"]:
            op["strength"] *= factor
        elif kind == "gaussian_blur":
            op["sigma_px"] *= factor
        elif kind == "motion_blur":
            # Odd centered length1 means no motion blur on tiny samples.
            radius = (op["length_px"] - 1) / 2
            op["length_px"] = 2 * round(radius * factor) + 1
        elif kind == "noise":
            op["std_uint8"] *= factor
        elif kind == "jpeg":
            op["quality"] = round(100 - (100 - op["quality"]) * factor)
        else:
            raise ValueError(f"Unknown imaging factor:{kind}")
    return adjusted


def from_operations(image, color, geometry, operations):
    if image.mode != "RGB" or color not in ("blue", "green", "yellow"):
        raise ValueError("Current imaging requires a blue/green/yellow RGB crop")
    if len(geometry["row_boxes"]) != 1:
        raise ValueError("Current imaging requires a single-row crop")
    nominal = size_strength(image.size)
    adjusted = attenuate(operations, image.size)
    output = replay(image, adjusted)
    check, detail = diagnostics(output, image, color, geometry)
    return output, dict(
        policy=POLICY,
        kind=POLICY,
        sampling_revision="approved-white-525-no-color-check",
        base_tier="strong",
        operations=adjusted,
        nominal_strength=nominal,
        actual_strength=nominal,
        size_reference=[47, 27],
        full_strength_dimensions=[94, 54],
        native_dimensions=list(image.size),
        white_tint_boost=1.0,
        white_cast_factors={},
        color_check=check,
        contrast_diagnostic=detail,
        rejected_attempts=[],
        diagnostics_only=True,
        geometry_changed=False,
        input_resize=False,
        readability_flag="inspect_blur"
        if not detail["passed"]
        else "contrast_passed_not_ocr_proof",
        human_readability_review_required=True,
    )


def apply(image, color, geometry, seed):
    """Fresh deterministic offline sample using only combined strong as its base."""
    _, base = combined_apply(image, color, geometry, seed)
    output, metadata = from_operations(image, color, geometry, base["operations"])
    metadata.update(seed=seed, base_rejected_attempts=base["rejected_attempts"])
    return output, metadata
