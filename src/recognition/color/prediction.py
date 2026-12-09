"""Probabilities in the declared color order; unknown is an abstention."""

from dataclasses import dataclass

import torch

from .model import CLASSES, SUPPORTED_CLASSES


@dataclass(frozen=True)
class ColorPrediction:
    color: str
    raw_color: str
    probabilities: tuple[float, ...]  # caller-declared classes order
    minimum_confidence: float
    calibrated: bool = False


def decode_color_logits(logits, *, minimum_confidence, classes=CLASSES):
    """Caller supplies a threshold; no production calibration is implied.

    An unknown result can arise for any input. Softmax confidence cannot establish
    rejection of arbitrary/unseen plate colors; no such capability is claimed.
    """
    classes = tuple(classes)
    if (
        not classes
        or len(set(classes)) != len(classes)
        or any(c not in SUPPORTED_CLASSES for c in classes)
    ):
        raise ValueError("Expected unique supported color names")
    if not 0.2 <= minimum_confidence <= 1:
        raise ValueError("minimum_confidence must be between0.2and1")
    if (
        logits.ndim != 2
        or logits.shape[0] < 1
        or logits.shape[1] != len(classes)
        or not logits.is_floating_point()
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Expected finite floating logits matching declared color classes")
    results = []
    for probabilities in logits.detach().float().softmax(-1).cpu().tolist():
        confidence = max(probabilities)
        index = probabilities.index(confidence)
        accepted = confidence >= minimum_confidence and probabilities.count(confidence) == 1
        results.append(
            ColorPrediction(
                color=classes[index] if accepted else "unknown",
                raw_color=classes[index],
                probabilities=tuple(probabilities),
                minimum_confidence=minimum_confidence,
            )
        )
    return results
