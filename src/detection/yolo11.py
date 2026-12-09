"""Pinned YOLO dependency identity; inference uses the native P2 path."""

import importlib.metadata
import os
from pathlib import Path

ULTRALYTICS_VERSION = "8.3.233"


def load_library(cache_dir=None):
    from plate_recognition.paths import location

    cache = Path(cache_dir) if cache_dir is not None else location("cache")
    settings_dir = cache / "ultralytics"
    settings_dir.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(settings_dir)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    if importlib.metadata.version("ultralytics") != ULTRALYTICS_VERSION:
        raise ValueError("Install the coordinator-locked ultralytics==" + ULTRALYTICS_VERSION)
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    return YOLO
