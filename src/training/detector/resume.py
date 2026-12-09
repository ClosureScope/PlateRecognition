"""Strict epoch recovery for the current detector recipe; no source migrations."""

import json
from pathlib import Path

import torch

from plate_recognition.detection.resolution import RESIZED_PROFILE
from plate_recognition.paths import PROJECT as PROJECT_ROOT
from plate_recognition.paths import read_json
from plate_recognition.training.detector.framework.resume import validate_resume
from plate_recognition.training.plate_detector.data import sha256


def validate_batched_resume(args, provenance, fingerprint):
    parent = args.resume.resolve().parent.parent.parent
    config = read_json(parent / "config.json")
    for key in ("precision", "architecture", "effective_batch_size", "debug_random_init"):
        if getattr(args, key) != config[key]:
            raise ValueError("Resume configuration changed: " + key)
    if Path(args.initialization).resolve() != Path(config["initialization"]).resolve():
        raise ValueError("Resume initialization changed")
    environment = json.loads((parent / "environment.json").read_text())
    for name, expected in environment["source_hashes"].items():
        if sha256(PROJECT_ROOT / name) != expected:
            raise ValueError("Resume training source changed: " + name)
    plan = validate_resume(args)
    if plan["data"] != provenance:
        raise ValueError("Resume data/sampling membership changed")
    state = torch.load(plan["checkpoint"], map_location="cpu", weights_only=False)
    if state.get("native_input_profile") != RESIZED_PROFILE:
        raise ValueError("Resume input profile changed")
    if state.get("native_fingerprint") != environment["native_fingerprint"]:
        raise ValueError("Parent checkpoint fingerprint mismatch")
    if state["native_fingerprint"] != fingerprint:
        raise ValueError("Resume recipe/source/batch policy changed")
    return plan
