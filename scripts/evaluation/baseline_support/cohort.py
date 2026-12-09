"""Rebuild baseline TEST inputs from frozen author annotations, without inference."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from common import ROOT, paths, read, rows, sha, write
from PIL import Image


def project_package():
    """Make the submitted source available inside independent baseline environments."""
    if "plate_recognition" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "plate_recognition",
            ROOT / "src/__init__.py",
            submodule_search_locations=[str(ROOT / "src")],
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)


def build_row(row, roots, crop_root):
    project_package()
    from plate_recognition.preprocessing.plate_rectification import rectify
    from plate_recognition.training.data.native_geometry import crop_geometry

    root = Path(roots[row["dataset"]]).resolve()
    source = (root / row["path"]).resolve()
    if Path(row["path"]).is_absolute() or not source.is_relative_to(root):
        raise ValueError("Source path escapes dataset root")
    if sha(source) != row["sha256"]:
        raise ValueError(f"Source image changed: {row['id']}")
    if row.get("label_path"):
        label = (root / row["label_path"]).resolve()
        if not label.is_relative_to(root) or sha(label) != row["label_sha256"]:
            raise ValueError(f"Author label changed: {row['id']}")
    with Image.open(source) as original:
        if original.getexif().get(274, 1) != 1:
            raise ValueError("Unexpected EXIF orientation")
        if list(original.size) != row["source_dimensions"]:
            raise ValueError("Source dimensions changed")
        rgb = np.asarray(original.convert("RGB"))
    crop_root.mkdir(parents=True, exist_ok=True)
    truth = []
    for index, plate in enumerate(row["plates"]):
        quad = plate.get("quad", plate.get("raw_quad"))
        geometry = crop_geometry(quad, rgb.shape[1], rgb.shape[0])
        crop, matrix = rectify(rgb, geometry["ordered_quad"])
        name = hashlib.sha256(f"{row['id']}:{index}".encode()).hexdigest() + ".png"
        target = crop_root / name
        if target.exists():
            with Image.open(target) as saved:
                if not np.array_equal(np.asarray(saved.convert("RGB")), np.asarray(crop)):
                    raise ValueError(f"Existing crop differs: {target}")
        else:
            temporary = target.with_suffix(".building")
            crop.save(temporary, format="PNG")
            temporary.replace(target)
        truth.append(
            dict(
                plate,
                quad=quad,
                crop_path="path:gt_crops/" + name,
                crop_sha256=sha(target),
                geometry=geometry,
                source_to_crop=matrix,
                crop_dimensions=list(crop.size),
            )
        )
    return dict(
        id=row["id"],
        path=f"dataset:{row['dataset']}/{row['path']}",
        sha256=row["sha256"],
        source=row["dataset"],
        dimensions=row["source_dimensions"],
        truth=truth,
    )


def prepare():
    import fcntl

    reference = read(ROOT / "docs/raw-data-reference-v8.json")
    split = paths.split_directory()
    if sha(split / "manifest.json") != reference["split_manifest_sha256"]:
        raise ValueError("Frozen split manifest changed")
    if sha(split / "test.jsonl") != reference["split_files_sha256"]["test.jsonl"]:
        raise ValueError("Frozen TEST changed")
    directory, crops = paths.location("cohort"), paths.location("gt_crops")
    directory.mkdir(parents=True, exist_ok=True)
    crops.mkdir(parents=True, exist_ok=True)
    with (
        (directory / "prepare.lock").open("a") as lock,
        (crops / "prepare.lock").open("a") as crop_lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(crop_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        destination = directory / "cohort.jsonl"
        if destination.exists():
            raise FileExistsError(
                "Cohort already exists; use verify, or configure a fresh location"
            )
        selected = list(rows(split / "test.jsonl"))
        if len(selected) != 39128 or sum(len(r["plates"]) for r in selected) != 39694:
            raise ValueError("Incomplete frozen TEST membership")
        temporary = destination.with_suffix(".building")
        with temporary.open("w") as stream:
            for index, row in enumerate(selected, 1):
                value = build_row(row, paths.dataset_roots(), crops)
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
                if index % 1000 == 0:
                    print("prepared", index, "/", len(selected), flush=True)
        temporary.replace(destination)
        write(
            directory / "preparation.json",
            dict(
                state="completed",
                scenes=len(selected),
                targets=39694,
                cohort_sha256=sha(destination),
                test_sha256=sha(split / "test.jsonl"),
                note="Native perspective resampling; no OCR scaling or model inference",
            ),
        )
