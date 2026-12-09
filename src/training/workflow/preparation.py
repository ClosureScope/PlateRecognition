"""Prepare task assets from the admitted raw reference. This module never starts a model."""

from pathlib import Path

from plate_recognition.paths import location
from plate_recognition.training.data.artifacts import ROOT, sha, write
from plate_recognition.training.data.ocr_synthetic import generate
from plate_recognition.training.data.split_raw import FILTER_POLICY, verify
from plate_recognition.training.detector.native.release import load_release, prepare_release

from .jobs import build_jobs, check_job
from .recipe import read, recipe_inputs
from .release import load, prepare

ARTIFACT_DIRECTORIES = (
    ("detector", "detector"),
    ("crops", "crops"),
    ("ocr_pool", "ocr-pool"),
    ("jobs", "jobs"),
)


def prepare_tasks(
    recipe_path, reference_path, roots, output, runs_root, task="all", *, mechanics_fixture=False
):
    recipe_path, reference_path = Path(recipe_path).resolve(), Path(reference_path).resolve()
    configured_outputs = output is None
    output = location("prepared") if configured_outputs else Path(output).resolve()
    runs_root = Path(runs_root).resolve()

    def target(name, suffix):
        return location(name) if configured_outputs else output / suffix

    recipe, _, _ = recipe_inputs(recipe_path)
    reference = read(reference_path)
    split_dir = (ROOT / recipe["data"]["split"]).resolve().parent
    if (
        reference.get("filter_policy") != FILTER_POLICY
        or reference.get("complete_official_source_scope") is not True
        or reference.get("seed") != recipe["seed"]
    ):
        raise ValueError("Complete current raw reference with the training seed is required")
    if task not in ("all", "detector", "color", "ocr"):
        raise ValueError("Choose all, detector, color or ocr")
    pin = reference["split_manifest_sha256"]
    roots = {k: Path(v).resolve() for k, v in roots.items()}
    if set(roots) != {"ccpd", "crpd", "ccpd-green"}:
        raise ValueError("All three original source roots are required")
    destinations = [
        output,
        *(target(n, s) for n, s in ARTIFACT_DIRECTORIES),
    ]
    if any(
        d.is_relative_to(p) or p.is_relative_to(d) for d in destinations for p in roots.values()
    ):
        raise ValueError("Prepared output must be separate from originals")
    verify(split_dir, roots, pin)
    split = read(split_dir / "manifest.json")
    if split["inventory_sha256"] != reference["inventory_sha256"]:
        raise ValueError("Raw reference and split inventory differ")
    identity = dict(
        recipe_sha256=sha(recipe_path),
        reference_sha256=sha(reference_path),
        split_sha256=pin,
        roots={k: str(v) for k, v in roots.items()},
        destinations={n: str(target(n, s)) for n, s in ARTIFACT_DIRECTORIES},
        task=task,
        runs_root=str(runs_root),
        mechanics_fixture=mechanics_fixture,
    )
    if output.exists():
        previous = read(output / "preparation.json")
        if previous["identity"] != identity:
            raise ValueError("Preparation inputs changed; choose a fresh output directory")
    else:
        output.mkdir(parents=True)
    receipt = dict(
        schema="final-task-preparation-1",
        identity=identity,
        state="building",
        training_started=False,
        test_pixels_decoded=False,
        artifacts={},
    )
    write(output / "preparation.json", receipt)
    try:
        if task in ("all", "detector"):
            detector = target("detector", "detector") / "selected.json"
            if detector.exists():
                meta, _ = load_release(detector)
                if meta["split_manifest_sha256"] != pin or meta["roots"] != identity["roots"]:
                    raise ValueError("Existing detector belongs to another split/source root")
            else:
                detector = prepare_release(split_dir, roots, detector.parent, pin)
            receipt["artifacts"]["detector"] = dict(path=str(detector), sha256=sha(detector))
        if task != "detector":
            crops = target("crops", "crops")
            if not crops.exists() or read(crops / "manifest.json").get("state") != "completed":
                prepare(
                    split_dir,
                    roots,
                    crops,
                    pin,
                    mechanics_fixture=mechanics_fixture,
                    resume=crops.exists(),
                )
            meta = load(crops, sha(crops / "manifest.json"), allow_fixtures=mechanics_fixture)[0]
            if meta["split_manifest_sha256"] != pin:
                raise ValueError("Existing crops belong to another split")
            pool, pool_pin = None, None
            if task != "color":
                pool = target("ocr_pool", "ocr-pool")
                config = (ROOT / recipe["ocr"]["synthetic_generation"]["config"]).resolve()
                if not pool.exists():
                    generate(config, split_dir, pin, pool)
                # Independent replay is mandatory before compiling any OCR job.
                from importlib.util import module_from_spec, spec_from_file_location

                spec = spec_from_file_location(
                    "ocr_reproduction", ROOT / "scripts/data/verify_ocr_reproduction.py"
                )
                verifier = module_from_spec(spec)
                spec.loader.exec_module(verifier)
                verifier.verify(config, split_dir, pin, pool)
                pool_pin = sha(pool / "manifest.json")
            jobs = target("jobs", "jobs")
            if jobs.exists():
                # Revalidate saved job contents and every pinned input.
                summary = read(jobs / "manifest.json")
                for name, digest in summary["jobs"].items():
                    path = jobs / f"{name}.json"
                    if sha(path) != digest:
                        raise ValueError("Previously compiled job changed")
                    check_job(read(path))
            else:
                build_jobs(
                    recipe_path,
                    crops,
                    sha(crops / "manifest.json"),
                    jobs,
                    runs_root,
                    pool=pool,
                    pool_sha256=pool_pin,
                    task="color" if task == "color" else "all",
                    mechanics_fixture=mechanics_fixture,
                )
            receipt["artifacts"]["jobs"] = dict(path=str(jobs), sha256=sha(jobs / "manifest.json"))
        receipt.update(
            state="prepared_not_trained",
            remaining_gates=[
                "target GPU native memory/throughput measurement",
                "bounded real pilot with complete VAL and epoch recovery",
            ],
        )
    except BaseException as error:
        receipt.update(state="failed", error=repr(error))
        raise
    finally:
        write(output / "preparation.json", receipt)
    return receipt
