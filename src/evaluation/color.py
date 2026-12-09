"""Independent phase-specific Color evaluation on frozen GT crops; no detector or OCR model."""

import argparse
import fcntl
import json

import cv2

from plate_recognition.detection.cpu_execution import configure_threads
from plate_recognition.paths import PROJECT, dataset_roots, location, resolve, split_directory
from plate_recognition.pipeline.runtime import native_crop
from plate_recognition.preprocessing.ocr_scale import load_policy
from plate_recognition.recognition.color.runtime import ColorReader
from plate_recognition.training.data.ocr_synthetic import load_train

from .color_metrics import summarize_color
from .io import image, rows, sha
from .io import write_portable as write
from .records import load_completed
from .scene import scene_truth


def run(args, reader_factory=ColorReader):
    args.threads = configure_threads(args.device, getattr(args, "threads", None))
    if args.split == "test" and not args.allow_test:
        raise ValueError("TEST inference requires --allow-test")
    if args.limit is not None and args.limit < 1:
        raise ValueError("Diagnostic limit must be positive")
    split = split_directory()
    load_train(split, args.split_sha256)
    selected = list(rows(split / f"{args.split}.jsonl"))
    if args.limit is not None:
        selected = selected[: args.limit]
    if not selected:
        raise ValueError("Empty evaluation cohort")
    assets = json.loads(args.assets.read_text())
    if sha(args.color) != assets["color"]["sha256"]:
        raise ValueError("Selected Color checkpoint SHA256 mismatch")
    policy = load_policy(args.split)
    protocol = dict(
        schema="phase-specific-color-gt-evaluation-v2",
        split=args.split,
        split_sha256=args.split_sha256,
        members_sha256=sha(split / f"{args.split}.jsonl"),
        checkpoint_sha256=sha(args.color),
        device=args.device,
        threads=args.threads,
        limit=args.limit,
        classes=["blue", "green", "yellow"],
        locks={name: sha(PROJECT / name) for name in ("uv.lock", "environments/cuda128/uv.lock")},
        color_input_policy=policy,
        source={
            str(p.relative_to(PROJECT)): sha(p) for p in sorted((PROJECT / "src").rglob("*.py"))
        },
    )
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists():
        if not args.resume or json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Existing output requires --resume with identical protocol")
    else:
        if any(args.output.iterdir()):
            raise ValueError("Output must be fresh")
        write(protocol_path, protocol)
    with (args.output / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output / "records.jsonl"
        references = {r["id"]: r for r in selected}
        completed = load_completed(path, references)
        reader = reader_factory(args.color, args.device, args.split)
        if reader.input_policy != policy:
            raise ValueError("Color input policy changed after protocol was frozen")
        roots = dataset_roots()
        try:
            with path.open("a", buffering=1) as stream:
                for row in selected:
                    if row["id"] in completed:
                        continue
                    source = (roots[row["dataset"]] / row["path"]).resolve()
                    if not source.is_relative_to(roots[row["dataset"]]):
                        raise ValueError("Source path escapes dataset root")
                    rgb = image(source, row["sha256"])[..., ::-1].copy()
                    truth = scene_truth(row)
                    crops = []
                    for target in truth:
                        value = dict(color="unknown", truth_color=target["color"], color_error=None)
                        try:
                            crop, geometry = native_crop(rgb, target["quad"])
                            value.update(reader.predict(crop), crop_geometry=geometry)
                        except (ValueError, cv2.error) as error:
                            value["color_error"] = str(error)
                        crops.append(value)
                    record = dict(
                        id=row["id"],
                        input_sha256=row["sha256"],
                        truth=truth,
                        predictions=[],
                        raw_detections=[],
                        gt_crops=crops,
                    )
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    completed[row["id"]] = record
                    write(
                        args.output / "status.json", dict(state="running", completed=len(completed))
                    )
            metrics = summarize_color(list(completed.values()))
            metrics = {
                k: v
                for k, v in metrics.items()
                if k.startswith("gt_") or k in {"classes", "prediction_columns"}
            }
            summary = dict(
                state="completed",
                scenes=len(completed),
                diagnostic=args.limit is not None,
                split=args.split,
                color_input_policy=policy,
                metrics=metrics,
                records_sha256=sha(path),
            )
            write(args.output / "summary.json", summary)
            write(args.output / "status.json", dict(state="completed", completed=len(completed)))
            return summary
        except BaseException as error:
            write(
                args.output / "status.json", dict(state="failed_or_interrupted", error=repr(error))
            )
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["evaluate"])
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--split-sha256", required=True)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--color", type=resolve, default=location("color_weights"))
    parser.add_argument("--assets", type=resolve, default=PROJECT / "configs/assets.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--output", type=resolve, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    run(parser.parse_args())
