"""Single-image CLI using the same model lifecycle as the Python API and GUI."""

import argparse
import hashlib
import json

import cv2

from plate_recognition.inference import PlateRecognizer, save_result
from plate_recognition.paths import PROJECT, resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=resolve, required=True)
    parser.add_argument("--output", type=resolve, required=True)
    for name in ("yolo", "svtr", "color"):
        parser.add_argument("--" + name, type=resolve)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--threads", type=int, default=None, help="CPU默认自动选择1–8线程；可覆盖")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a fresh prediction output")
    # Preserve explicit checkpoint overrides; default assets retain strict SHA checks.
    assets = None
    if any(getattr(args, name) is not None for name in ("yolo", "svtr", "color")):
        assets = json.loads((PROJECT / "configs/assets.json").read_text(encoding="utf-8"))
        for name in ("yolo", "svtr", "color"):
            path = getattr(args, name)
            if path is not None:
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                entry = assets[name]
                if digest != entry["sha256"]:
                    entry["selected_epoch"] = None
                entry.update(path=str(path), sha256=digest)
    cv2.setNumThreads(1)
    engine = PlateRecognizer(
        device=args.device, precision=args.precision, threads=args.threads, assets=assets
    )
    result = engine.recognize_file(args.image)
    # Keep the existing predict JSON fields; API/GUI may expose additional metadata.
    output = {
        key: result[key]
        for key in (
            "execution",
            "detector_input",
            "raw_detections",
            "predictions",
            "failures",
            "ocr_input_policy",
            "color_input_policy",
        )
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_result(output, args.output)


if __name__ == "__main__":
    main()
