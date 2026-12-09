"""V2 synthetic imaging sampled on native clean parents during TRAIN only."""

import hashlib
import random

import numpy as np

from plate_recognition.training.recognition.imaging_adaptive import apply


def apply_clean(image, row, geometry, seed, epoch, identity, *, draw_token=None):
    if geometry["degradation"]["policy"] != "clean":
        raise ValueError("Dynamic imaging requires a clean unaugmented synthetic parent")
    draw_token = random.getrandbits(64) if draw_token is None else draw_token
    draw_seed = int(
        hashlib.sha256(f"dynamic-v3:{seed}:{epoch}:{identity}:{draw_token}".encode()).hexdigest()[
            :16
        ],
        16,
    )
    output, metadata = apply(image, row["color_family"], geometry, draw_seed)
    metadata.update(
        draw_token=draw_token, epoch=epoch, parent_identity=identity, source_policy="clean"
    )
    return np.array(output), metadata
