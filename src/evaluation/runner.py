"""Pinned YOLO/SVTR/Color batch VAL/TEST evaluation."""

import argparse
import json
import os

import cv2
import torch

from plate_recognition.detection.cpu_execution import configure_threads
from plate_recognition.detection.tiling import load_policy as detector_policy
from plate_recognition.paths import (
    dataset_roots,
    location,
    resolve,
    split_directory,
    transform,
)
from plate_recognition.pipeline.runtime import (
    NativeDetector,
    SVTRReader,
)
from plate_recognition.preprocessing.ocr_scale import load_policy
from plate_recognition.preprocessing.predicted_crop import POLICY as CROP_POLICY
from plate_recognition.recognition.color.runtime import ColorReader
from plate_recognition.training.data.artifacts import ROOT, sha
from plate_recognition.training.data.ocr_synthetic import load_train
from plate_recognition.training.data.split_raw import iter_rows

from .io import write_portable as write
from .localization import module_localization
from .matching import match
from .metrics import summarize_text
from .records import load_completed
from .scene import evaluate_scene


def run(
    args, detector_factory=NativeDetector, reader_factory=SVTRReader, color_factory=ColorReader
):
    args.threads = configure_threads(args.device, getattr(args, "threads", None))
    if args.split == "test" and not args.allow_test:
        raise ValueError("TEST inference requires explicit --allow-test; select on VAL first")
    if args.limit is not None and args.limit < 1:
        raise ValueError("Diagnostic --limit must be positive")
    split_dir = args.split_dir.resolve()
    if sha(split_dir / "manifest.json") != args.split_sha256:
        raise ValueError("Split manifest SHA256 mismatch")
    # Authenticate all memberships and group isolation before any inference.
    load_train(split_dir, args.split_sha256)
    expected = list(iter_rows(split_dir / f"{args.split}.jsonl"))
    roots = dataset_roots()
    if set(roots) != {"ccpd", "crpd", "ccpd-green"}:
        raise ValueError("All three explicit original dataset roots are required")
    manifest = json.loads(args.assets.read_text())
    color_path = getattr(args, "color", None)
    for name in ("yolo", "svtr", "color") if color_path is not None else ("yolo", "svtr"):
        path = getattr(args, name).resolve()
        if sha(path) != manifest[name]["sha256"]:
            raise ValueError(f"Selected {name} checkpoint SHA256 mismatch")
    if args.limit is not None:
        expected = expected[: args.limit]
    if not expected:
        raise ValueError("Empty evaluation cohort")
    ocr_policy = load_policy(args.split)
    inputs = {
        "prediction_crop_policy": CROP_POLICY,
        "detector_input_policy": detector_policy(args.split),
        "color_enabled": color_path is not None,
        "color_input_policy": ocr_policy if color_path is not None else None,
        "ocr_input_policy": ocr_policy,
        "split": args.split,
        "split_sha256": args.split_sha256,
        "members_sha256": sha(split_dir / f"{args.split}.jsonl"),
        "assets": manifest,
        "roots": transform({k: str(v) for k, v in roots.items()}),
        "device": args.device,
        "precision": args.precision,
        "threads": args.threads,
        "cpu_execution": "fused-channels-last-buffer-batch1"
        if torch.device(args.device).type == "cpu"
        else None,
        "limit": args.limit,
        "expected": len(expected),
        "source": {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "src").rglob("*.py"))},
        "locks": {p: sha(ROOT / p) for p in ["uv.lock", "environments/cuda128/uv.lock"]},
        "policy": (
            "text-blind quad IoU>=.5; ignore separators; native rectification; "
            "Color/OCR native on VAL, configured height bounds on TEST; fixed thresholds"
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if not args.resume or json.loads(protocol_path.read_text()) != transform(inputs):
            raise ValueError("Existing output requires --resume with identical protocol")
    else:
        if any(args.output.iterdir()):
            raise ValueError("Output must be fresh")
        write(protocol_path, inputs)
    # Lock avoids concurrent writers without changing the frozen protocol.
    lock = args.output / "worker.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise ValueError(
            "Worker lock exists; confirm prior worker ended before removing it"
        ) from error
    os.close(descriptor)
    try:
        records_path = args.output / "records.jsonl"
        references = {r["id"]: r for r in expected}
        completed = load_completed(records_path, references)
        detector = detector_factory(
            args.yolo, args.device, args.precision, args.split, threads=args.threads
        )
        reader = reader_factory(args.svtr, args.device, args.split)
        color_reader = (
            color_factory(color_path, args.device, args.split) if color_path is not None else None
        )
        if color_reader is not None and color_reader.input_policy != ocr_policy:
            raise ValueError("Color input policy changed after protocol was frozen")
        if hasattr(reader, "input_policy") and reader.input_policy != ocr_policy:
            raise ValueError("OCR input policy changed after protocol was frozen")
        write(args.output / "status.json", dict(state="running", completed=len(completed)))
        with records_path.open("a", buffering=1) as stream:
            for row in expected:
                if row["id"] in completed:
                    continue
                record = evaluate_scene(row, roots, detector, reader, color_reader)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                completed[row["id"]] = record
                write(args.output / "status.json", dict(state="running", completed=len(completed)))
        if set(completed) != set(references):
            raise ValueError("Incomplete evaluation membership")
        records = [completed[row["id"]] for row in expected]
        localization = module_localization(
            [dict(r, predictions=r["detector_predictions"]) for r in records], match, native=True
        )
        summary = dict(
            split=args.split,
            diagnostic=args.limit is not None,
            scenes=len(records),
            localization=localization,
            text=summarize_text(records),
            records_sha256=sha(records_path),
            protocol_sha256=sha(protocol_path),
            reference_scores_reproduced=None,
            detector_input_policy=detector_policy(args.split),
            ocr_input_policy=ocr_policy,
        )
        if color_reader is not None:
            from .color_metrics import summarize_color

            summary["color"] = summarize_color(records)
            summary["color_input_policy"] = color_reader.input_policy
        write(args.output / "summary.json", summary)
        write(
            args.output / "status.json", dict(state="completed", diagnostic=args.limit is not None)
        )
        return summary
    except BaseException as error:
        write(args.output / "status.json", dict(state="failed_or_interrupted", error=repr(error)))
        raise
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    command = sub.add_parser("evaluate")
    command.add_argument("--yolo", type=resolve, default=location("yolo_weights"))
    command.add_argument("--svtr", type=resolve, default=location("svtr_weights"))
    command.add_argument("--color", type=resolve, default=location("color_weights"))
    command.add_argument("--device", default="cuda")
    command.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    command.add_argument("--threads", type=int, default=None, help="CPU默认自动选择1–8线程；可覆盖")
    command.add_argument("--output", type=resolve, required=True)
    command.add_argument("--split-dir", type=resolve, default=split_directory())
    command.add_argument("--split-sha256", required=True)
    command.add_argument("--assets", type=resolve, default=ROOT / "configs/assets.json")
    command.add_argument("--split", choices=["val", "test"], default="val")
    command.add_argument("--allow-test", action="store_true")
    command.add_argument("--limit", type=int)
    command.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.threads = configure_threads(args.device, args.threads)
    cv2.setNumThreads(1)
    run(args)


if __name__ == "__main__":
    main()
