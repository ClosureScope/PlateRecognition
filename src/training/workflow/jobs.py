"""Compile and validate pinned Color/SVTR jobs; command dispatch lives in workflow.cli."""

import uuid
from itertools import islice
from pathlib import Path

from plate_recognition.paths import transform
from plate_recognition.training.data.artifacts import ROOT, sha, write

from .data import TaskDataset
from .recipe import job_parameters as job_parameters
from .recipe import read as read
from .recipe import recipe_inputs as recipe_inputs
from .release import load
from .sampling import make_batches


def validate_job(job):
    job.update(transform(job, expand=True))
    if job.get("schema") != "final-color-ocr-job-1" or {
        "plate_color": "plate-color-cnn",
        "line_ocr": "svtr",
    }.get(job.get("task")) != job.get("architecture"):
        raise ValueError("Compiled Color/SVTR job required")
    policy = job["final_data"]
    for key in ("recipe", "control"):
        if sha(policy[key + "_path"]) != policy[key + "_sha256"]:
            raise ValueError("Final job input configuration changed: " + key)
    recipe, control_path, control = recipe_inputs(policy["recipe_path"])
    if str(control_path) != policy["control_path"]:
        raise ValueError("Training control path changed")
    expected = job_parameters(recipe, control, job["task"], job["architecture"])
    if any((job.get(k) != v for k, v in expected.items())):
        raise ValueError("Final job parameters differ from the pinned recipe")
    if any(
        job.get(k)
        for k in (
            "train_limit",
            "parent_draws",
            "ocr_hybrid",
            "support_policy",
            "synthetic_validation",
        )
    ):
        raise ValueError("Training jobs cannot reuse historical scopes, plans, truncation or draws")
    if job["task"] == "line_ocr":
        config_path = (ROOT / recipe["ocr"]["synthetic_generation"]["config"]).resolve()
        if sha(config_path) != policy["ocr_pool"]["config_sha256"]:
            raise ValueError("OCR generation configuration changed")


def check_job(job):
    validate_job(job)
    train, val = (TaskDataset(job, "train"), TaskDataset(job, "validation"))
    batches = make_batches(train, job)
    first = batches.audit()
    if {r["group_id"] for r in islice(train.rows, train.real_count)} & {
        r["group_id"] for r in val.rows
    }:
        raise ValueError("Final crop groups cross TRAIN/VAL")
    return dict(
        state="job_preflight_passed",
        task=job["task"],
        architecture=job["architecture"],
        train=train.fingerprint,
        validation=val.fingerprint,
        first_epoch_examples=sum(len(b) for b in batches),
        first_epoch_sampling=first,
        input_resize=False,
        validation_augmentation=False,
        validation_resampling=False,
        pixels_read=False,
        training_started=False,
        gpu_capacity_measured=False,
    )


def build_jobs(
    recipe_path,
    release,
    release_sha256,
    output,
    runs_root,
    *,
    pool=None,
    pool_sha256=None,
    task="ocr",
    device=None,
    threads=None,
    mechanics_fixture=False,
):
    recipe_path, release = Path(recipe_path).resolve(), Path(release).resolve()
    output, runs_root = Path(output).resolve(), Path(runs_root).resolve()
    recipe, control_path, control = recipe_inputs(recipe_path)
    print("Loading and authenticating native crop release", flush=True)
    meta = load(release, release_sha256, allow_fixtures=mechanics_fixture)[0]
    if Path(ROOT / recipe["data"]["split"]).resolve().parent != Path(meta["split_dir"]).resolve():
        raise ValueError("Crop release belongs to a different raw split path")
    if task not in ("all", "color", "ocr"):
        raise ValueError("Choose all, color or ocr")
    task_inputs = dict(
        recipe_path=str(recipe_path),
        recipe_sha256=sha(recipe_path),
        control_path=str(control_path),
        control_sha256=sha(control_path),
        release_sha256=release_sha256,
    )
    if task != "color":
        if not pool or not pool_sha256:
            raise ValueError("OCR jobs require an explicitly pinned, independently reproduced pool")
        pool = Path(pool).resolve()
        if sha(pool / "manifest.json") != pool_sha256:
            raise ValueError("OCR pool manifest differs from requested pin")
        task_inputs["ocr_pool"] = dict(
            path=str(pool),
            manifest_sha256=pool_sha256,
            reproduction_sha256=sha(pool / "reproduction.json"),
            config_sha256=sha(ROOT / recipe["ocr"]["synthetic_generation"]["config"]),
        )
    definitions = []
    if task != "ocr":
        definitions.append(("color", "plate_color", "plate-color-cnn"))
    if task != "color":
        definitions.extend(
            (f"ocr-{arch}", "line_ocr", arch) for arch in recipe["ocr"]["architectures"]
        )
    jobs, checks = {}, {}
    for name, task_name, arch in definitions:
        job = dict(
            schema="final-color-ocr-job-1",
            **job_parameters(recipe, control, task_name, arch),
            device=device or recipe["device"],
            threads=threads or recipe["threads"],
            data_root=str(release),
            output=str(runs_root / name),
            final_data={
                k: v for k, v in task_inputs.items() if k != "ocr_pool" or task_name == "line_ocr"
            },
            allow_debug_fixtures=mechanics_fixture,
        )
        print(f"Preflighting {name}", flush=True)
        checks[name] = check_job(job)
        print(
            f"{name}: preflight passed, epoch1={checks[name]['first_epoch_examples']}", flush=True
        )
        jobs[name] = job
    # Preflight all jobs before publishing any job files. Nothing starts training.
    if output.exists():
        raise FileExistsError("Choose a fresh job directory")
    published_output = output
    output = output.with_name(output.name + ".building-" + uuid.uuid4().hex)
    output.mkdir(parents=True)
    for name, job in jobs.items():
        write(output / f"{name}.json", job)
        write(output / f"{name}-check.json", checks[name])
    summary = dict(
        state="jobs_prepared_not_started",
        jobs={name: sha(output / f"{name}.json") for name in jobs},
        split_manifest_sha256=meta["split_manifest_sha256"],
        release_sha256=release_sha256,
        training_started=False,
        remaining_gates=[
            "native GPU memory/throughput",
            "bounded real pilot",
            "real epoch recovery",
        ],
    )
    write(output / "manifest.json", summary)
    output.replace(published_output)
    return summary
