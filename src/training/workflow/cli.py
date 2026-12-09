"""Explicit Color/SVTR preparation, job inspection, capacity and train/resume commands."""

import argparse
import json

from plate_recognition.paths import dataset_roots, location, resolve
from plate_recognition.training.data.artifacts import ROOT

from .jobs import build_jobs, check_job, validate_job
from .recipe import read
from .release import prepare


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    all_tasks = sub.add_parser("prepare", help="Build pinned native task assets/jobs; never train")
    all_tasks.add_argument("--recipe", type=resolve, default=ROOT / "configs/training.json")
    all_tasks.add_argument(
        "--reference", type=resolve, default=ROOT / "docs/raw-data-reference-v8.json"
    )
    all_tasks.add_argument("--output", type=resolve, default=None)
    all_tasks.add_argument("--runs-root", type=resolve, default=location("runs"))
    all_tasks.add_argument("--task", choices=("all", "detector", "color", "ocr"), default="ocr")
    crops = sub.add_parser("prepare-crops", help="Rectify original TRAIN/VAL only; no training")
    crops.add_argument("--split-dir", type=resolve, required=True)
    crops.add_argument("--split-sha256", required=True)
    for family in ("ccpd", "ccpd-green", "crpd"):
        crops.add_argument("--" + family, type=resolve, required=True)
    crops.add_argument("--output", type=resolve, required=True)
    compile_jobs = sub.add_parser("jobs", help="Write and preflight jobs; never start them")
    compile_jobs.add_argument("--recipe", type=resolve, default=ROOT / "configs/training.json")
    compile_jobs.add_argument("--release", type=resolve, required=True)
    compile_jobs.add_argument("--release-sha256", required=True)
    compile_jobs.add_argument("--pool", type=resolve)
    compile_jobs.add_argument("--pool-sha256")
    compile_jobs.add_argument("--task", choices=("all", "color", "ocr"), default="ocr")
    compile_jobs.add_argument("--output", type=resolve, required=True)
    compile_jobs.add_argument("--runs-root", type=resolve, required=True)
    compile_jobs.add_argument("--device")
    compile_jobs.add_argument("--threads", type=int)
    check = sub.add_parser("check", help="Inspect actual data and epoch1 membership; no training")
    check.add_argument("--job", type=resolve, default=location("jobs") / "ocr-svtr.json")
    capacity = sub.add_parser(
        "capacity", help="Explicit synthetic GPU memory probe; no real training"
    )
    capacity.add_argument("--job", type=resolve, required=True)
    capacity.add_argument("--output", type=resolve, required=True)
    capacity.add_argument(
        "--plan-only", action="store_true", help="Metadata only; no GPU allocation"
    )
    run = sub.add_parser("run", help="Explicitly start one job; never invoked by preparation")
    run.add_argument("--job", type=resolve, default=location("jobs") / "ocr-svtr.json")
    run.add_argument(
        "--output", type=resolve, help="Fresh output for resume or another explicit run"
    )
    run.add_argument("--resume", type=resolve)
    run.add_argument("--parent-sha256")
    run.add_argument("--stop-after-epoch", type=int, default=0)
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "prepare":
        from .preparation import prepare_tasks

        result = prepare_tasks(
            args.recipe,
            args.reference,
            dataset_roots(),
            args.output,
            args.runs_root,
            task=args.task,
        )
    elif args.command == "prepare-crops":
        result = prepare(
            args.split_dir,
            {f: getattr(args, f.replace("-", "_")) for f in ("ccpd", "ccpd-green", "crpd")},
            args.output,
            args.split_sha256,
        )
    elif args.command == "jobs":
        result = build_jobs(
            args.recipe,
            args.release,
            args.release_sha256,
            args.output,
            args.runs_root,
            pool=args.pool,
            pool_sha256=args.pool_sha256,
            task=args.task,
            device=args.device,
            threads=args.threads,
        )
    elif args.command == "check":
        result = check_job(read(args.job))
    elif args.command == "capacity":
        from .capacity import capacity_plan, measure_capacity

        result = (
            capacity_plan(read(args.job))
            if args.plan_only
            else measure_capacity(args.job, args.output)
        )
    else:
        from plate_recognition.training.recognition.runner import run_job

        job = read(args.job)
        validate_job(job)
        if args.output:
            job["output"] = str(args.output.resolve())
        run_job(
            job,
            resume=args.resume,
            parent_sha256=args.parent_sha256,
            stop_after_epoch=args.stop_after_epoch,
        )
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
