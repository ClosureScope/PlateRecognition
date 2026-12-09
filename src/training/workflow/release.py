"""Authenticate the new split and rectify TRAIN/VAL at their original sampling scale."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, zip_longest
from pathlib import Path

import numpy as np
from PIL import Image

from plate_recognition.paths import PROJECT, read_json, transform
from plate_recognition.preprocessing.plate_rectification import rectify
from plate_recognition.recognition.sequence.native import ORDINARY_VOCABULARY
from plate_recognition.training.data.artifacts import sha
from plate_recognition.training.data.ocr_synthetic import load_train, valid_real_text
from plate_recognition.training.data.split_raw import iter_rows
from plate_recognition.training.recognition.data import safe_path

SCHEMA = "final-native-color-ocr-crops-2"
COLORS = ("blue", "green", "yellow")
_VERIFIED_RELEASE = None


def ordered_quad(plate, width, height):
    from plate_recognition.training.data.native_geometry import crop_geometry

    return np.asarray(
        crop_geometry(plate.get("quad", plate.get("raw_quad")), width, height)["ordered_quad"]
    )


def source_dimensions(split_dir, scenes, roots, pin):
    """Record TRAIN headers once; subsequent metadata-only checks use this pinned sidecar."""
    path = split_dir / "source-dimensions.json"
    from plate_recognition.training.data.journal import atomic_json

    if path.exists():
        cache = json.loads(path.read_text())
        if cache.get("split_manifest_sha256") != pin:
            raise ValueError("Source dimensions belong to another split")
        return path
    dimensions = {}
    for scene in scenes:
        if scene["split"] != "train" or not scene["plates"]:
            continue
        with Image.open(safe_path(roots[scene["dataset"]], scene["path"])) as image:
            if image.getexif().get(274, 1) != 1:
                raise ValueError(f"Nonidentity EXIF: {scene['id']}")
            dimensions[scene["id"]] = [scene["sha256"], *image.size]
        if len(dimensions) % 20000 == 0:
            print(f"Recorded {len(dimensions)} native TRAIN image headers", flush=True)
    atomic_json(path, dict(split_manifest_sha256=pin, scenes=dimensions, test_pixels_read=False))
    return path


def _crop_scene(scene, roots, output, expected_parents):
    from plate_recognition.training.data.native_geometry import crop_geometry

    if scene.get("annotation_status") == "partial":
        raise ValueError(f"Partial scene needs explicit admission: {scene['id']}")
    path = safe_path(roots[scene["dataset"]], scene["path"])
    if sha(path) != scene["sha256"]:
        raise ValueError("Source bytes changed during crop preparation")
    with Image.open(path) as image:
        if image.getexif().get(274, 1) != 1:
            raise ValueError(f"Nonidentity EXIF: {scene['id']}")
        width, height = image.size
        if scene.get("source_dimensions") and scene["source_dimensions"] != [width, height]:
            raise ValueError("Source header dimensions differ from frozen split")
        rgb = np.asarray(image.convert("RGB"))
    rows = []
    for i, plate in enumerate(scene["plates"]):
        parent_id = f"{scene['id']}:plate-{i:03d}"
        if (
            plate["color"] not in COLORS
            or plate["layout"] != "single"
            or not plate.get("text_known", True)
            or not valid_real_text(plate["text"])
        ):
            raise ValueError(f"Color/OCR label needs explicit admission: {parent_id}")
        geometry = crop_geometry(plate.get("quad", plate.get("raw_quad")), width, height)
        crop, matrix = rectify(rgb, np.asarray(geometry["ordered_quad"]))
        if scene["split"] == "train" and (
            parent_id not in expected_parents
            or expected_parents[parent_id]["dimensions"] != list(crop.size)
        ):
            raise ValueError("Native crop geometry differs from OCR TRAIN reference")
        relative = f"images/{scene['split']}/{sha_text(parent_id)}.png"
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".partial")
        crop.save(temporary, format="PNG")
        temporary.replace(destination)
        w, h = crop.size
        base = dict(
            parent_plate_id=parent_id,
            split="validation" if scene["split"] == "val" else "train",
            source_split=scene["split"],
            source_sample_id=scene["id"],
            source_plate_index=i,
            source_image_sha256=scene["sha256"],
            source_label_sha256=scene["label_sha256"],
            source_dataset=scene["dataset"],
            source_path=scene["path"],
            group_id=scene["group_id"],
            synthetic=False,
            layout="single",
            color_family=plate["color"],
            path=relative,
            sha256=sha(destination),
            source_dimensions=[width, height],
            crop_dimensions=[w, h],
            valid_content_dimensions=[w, h],
            model_input_dimensions=None,
            source_quad=plate.get("quad", plate.get("raw_quad")),
            ordered_source_quad=geometry["ordered_quad"],
            geometry=geometry,
            source_to_crop=matrix,
            input_resize=False,
            native_sampling="native perspective warp from unchanged source corners",
            text=plate["text"],
            plate_text=plate["text"],
            row_count=1,
        )
        rows.extend(
            [
                dict(
                    base,
                    id=parent_id + ":color",
                    task="plate_color",
                    sample_unit="whole_plate",
                    color_index=COLORS.index(plate["color"]),
                ),
                dict(
                    base,
                    id=parent_id + ":row0",
                    task="line_ocr",
                    sample_unit="text_line",
                    row_text=plate["text"],
                    parent_layout="single",
                    parent_row_texts=[plate["text"]],
                    parent_path=relative,
                    row_index=0,
                    row_loss_weight=1.0,
                    row_box_in_parent=[0, 0, w, h],
                ),
            ]
        )
    return dict(scene_id=scene["id"], rows=rows)


def prepare(
    split_dir,
    roots,
    output,
    expected_split_sha256,
    *,
    mechanics_fixture=False,
    resume=False,
    workers=4,
):
    from plate_recognition.training.data.journal import atomic_json, recover_lines

    if type(workers) is not int or workers < 1:
        raise ValueError("Positive crop worker count required")
    source_lineage = []
    split_dir, output = Path(split_dir).resolve(), Path(output).resolve()
    roots = {k: Path(v).resolve() for k, v in roots.items()}
    if set(roots) != {"ccpd", "ccpd-green", "crpd"} or not all(p.is_dir() for p in roots.values()):
        raise ValueError("Three explicit original dataset roots required")
    if output.exists() and not resume:
        raise FileExistsError("Choose a fresh crop release or explicitly resume preparation")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in roots.values()):
        raise ValueError("Crops and original source trees must be separate")
    # Authenticate metadata with the frozen OCR loader, streaming the full split.
    # Do not add a dimensions sidecar to a hash-frozen split after pool generation.
    train_reference = load_train(split_dir, expected_split_sha256)
    from plate_recognition.training.data.disk_rows import DiskRows

    scenes = DiskRows.from_jsonl(split_dir / "all.jsonl", sha(split_dir / "all.jsonl"))
    for index, scene in enumerate(scenes, 1):
        root = roots[scene["dataset"]]
        for key, checksum in (("path", "sha256"), ("label_path", "label_sha256")):
            if scene[key] is not None:
                path = safe_path(root, scene[key])
                if path.is_symlink() or sha(path) != scene[checksum]:
                    raise ValueError(f"Source bytes differ: {scene['id']}: {key}")
        if index % 50000 == 0:
            print(f"Verified {index}/{len(scenes)} source image/label hashes", flush=True)
    metadata_dimensions = all(
        scene.get("source_dimensions")
        for scene in scenes
        if scene["split"] == "train" and scene["plates"]
    )
    dimensions_path = (
        None
        if metadata_dimensions
        else source_dimensions(split_dir, scenes, roots, expected_split_sha256)
    )
    expected_parents = {p["id"]: p for p in train_reference}
    identity = dict(
        split_manifest_sha256=expected_split_sha256,
        source_dimensions_sha256=sha(dimensions_path) if dimensions_path else None,
        source_dimensions_origin="split-metadata" if metadata_dimensions else "split-sidecar",
        roots={k: str(v) for k, v in roots.items()},
        source_sha256=sha(__file__),
        geometry_sha256=sha(PROJECT / "src/preprocessing/native_geometry.py"),
        debug_fixture=mechanics_fixture,
    )
    if output.exists():
        previous = read_json(output / "manifest.json")
        source_lineage = previous.get("source_execution_lineage", [])
        if previous.get("preparation_identity") != identity:
            raise ValueError("Crop preparation identity changed; preserve partial output")
        if previous.get("state") == "completed":
            load(output, sha(output / "manifest.json"), allow_fixtures=mechanics_fixture)
            return previous
    else:
        output.mkdir(parents=True)
    atomic_json(
        output / "manifest.json",
        dict(
            schema=SCHEMA,
            state="building",
            preparation_identity=transform(identity),
            source_execution_lineage=source_lineage,
        ),
    )
    eligible_count = sum(s["split"] != "test" and bool(s["plates"]) for s in scenes)
    eligible = (s for s in scenes if s["split"] != "test" and s["plates"])
    journal = output / "scene-journal.jsonl"
    completed = 0
    for entry in recover_lines(journal):
        scene = next(eligible, None)
        if scene is None or entry["scene_id"] != scene["id"]:
            raise ValueError("Crop journal membership/order changed")
        for row in entry["rows"]:
            if sha(output / row["path"]) != row["sha256"]:
                raise ValueError("Previously committed crop bytes changed")
        completed += 1
    print(f"Native crops: resuming {completed}/{eligible_count} completed scenes", flush=True)

    def process(scene):
        return _crop_scene(scene, roots, output, expected_parents)

    with (
        journal.open("a", encoding="utf-8") as stream,
        ThreadPoolExecutor(max_workers=workers) as executor,
    ):
        index = completed
        while batch := list(islice(eligible, max(1, workers * 2))):
            for entry in executor.map(process, batch):
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                stream.flush()
                index += 1
                if index % 1000 == 0:
                    print(f"Native crops: {index}/{eligible_count} scenes", flush=True)
    counts, count = Counter(), 0
    with (output / "records.jsonl").open("w", encoding="utf-8") as stream:
        for entry in recover_lines(journal):
            for row in entry["rows"]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[f"{row['task']}:{row['split']}:{row['color_family']}"] += 1
                count += 1
    if sha(split_dir / "manifest.json") != expected_split_sha256:
        raise ValueError("Pinned split changed during crop preparation")
    for task in ("plate_color", "line_ocr"):
        for split in ("train", "validation"):
            if not any(k.startswith(f"{task}:{split}:") and v for k, v in counts.items()):
                raise ValueError(f"Empty crop task/split: {task}/{split}")
    meta = dict(
        schema=SCHEMA,
        state="completed",
        debug_fixture=mechanics_fixture,
        preparation_identity=identity,
        split_dir=str(split_dir),
        split_manifest_sha256=expected_split_sha256,
        source_dimensions_sha256=sha(dimensions_path) if dimensions_path else None,
        source_dimensions_origin="split-metadata" if metadata_dimensions else "split-sidecar",
        records_sha256=sha(output / "records.jsonl"),
        records_path="records.jsonl",
        count=count,
        counts=dict(counts),
        classes=list(COLORS),
        vocabulary=list(ORDINARY_VOCABULARY),
        train_reference_sha256=sha_text(train_reference),
        source_sha256=identity,
        source_execution_lineage=source_lineage,
        input_resize=False,
        test_pixels_decoded=False,
        training_started=False,
        geometry_policy="unchanged in-image source corners; invalid geometry rejected",
    )
    atomic_json(output / "manifest.json", transform(meta))
    return meta


def sha_text(value):
    from plate_recognition.training.data.split_raw import digest

    return digest(value)


def verify_real_coverage(split_dir, rows):
    """Require both tasks to retain every TRAIN/VAL plate in the detector's pinned split."""

    def expected_records():
        for scene in iter_rows(Path(split_dir) / "all.jsonl"):
            if scene["split"] == "test":
                continue
            for index, plate in enumerate(scene["plates"]):
                parent = f"{scene['id']}:plate-{index:03d}"
                base = dict(
                    parent_plate_id=parent,
                    source_sample_id=scene["id"],
                    source_plate_index=index,
                    source_split=scene["split"],
                    split="validation" if scene["split"] == "val" else "train",
                    source_image_sha256=scene["sha256"],
                    source_label_sha256=scene["label_sha256"],
                    source_dataset=scene["dataset"],
                    source_path=scene["path"],
                    group_id=scene["group_id"],
                    source_quad=plate.get("quad", plate.get("raw_quad")),
                    synthetic=False,
                    layout=plate["layout"],
                    color_family=plate["color"],
                    text=plate["text"],
                    plate_text=plate["text"],
                )
                yield dict(
                    base,
                    id=parent + ":color",
                    task="plate_color",
                    color_index=COLORS.index(plate["color"]),
                )
                yield dict(base, id=parent + ":row0", task="line_ocr", row_text=plate["text"])

    for expected, actual in zip_longest(expected_records(), rows):
        if expected is None or actual is None:
            raise ValueError(
                "Color/OCR coverage differs from the detector split's positive targets"
            )
        if any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Color/OCR source target or split differs: {expected['id']}")


def load(root, expected_sha256, *, allow_fixtures=False):
    global _VERIFIED_RELEASE
    root = Path(root).resolve()
    if sha(root / "manifest.json") != expected_sha256:
        raise ValueError("Native crop manifest changed")
    meta = read_json(root / "manifest.json")
    if (
        meta.get("schema") != SCHEMA
        or meta.get("state") != "completed"
        or meta.get("input_resize") is not False
        or meta.get("test_pixels_decoded") is not False
        or (meta.get("debug_fixture") is not False and not allow_fixtures)
    ):
        raise ValueError("Completed native task crops required; debug fixtures are disabled")
    # Reuse the verified metadata only when ALL underlying file bytes still
    # match. Four models and train/validation share one release; re-parsing the
    # same large JSONL repeatedly is unnecessary. PNGs remain checked on read.
    records = safe_path(root, meta["records_path"])
    actual_records_sha256 = sha(records)
    if actual_records_sha256 != meta["records_sha256"]:
        raise ValueError("Crop records changed")
    split_dir = Path(meta["split_dir"])
    sidecar = split_dir / "source-dimensions.json"
    cache_key = (
        str(root),
        expected_sha256,
        actual_records_sha256,
        tuple(
            sha(split_dir / name)
            for name in ("manifest.json", "all.jsonl", "train.jsonl", "val.jsonl", "test.jsonl")
        ),
        sha(sidecar) if sidecar.exists() else None,
    )
    if _VERIFIED_RELEASE is not None and _VERIFIED_RELEASE[0] == cache_key:
        cached_meta, rows, parents = _VERIFIED_RELEASE[1]
        return dict(cached_meta), rows, parents
    # load_train authenticates every split metadata file, including grouping.
    if meta.get("source_dimensions_origin") == "split-metadata":
        if meta.get("source_dimensions_sha256") is not None:
            raise ValueError("Unexpected dimensions sidecar for metadata-native release")
    elif meta.get("source_dimensions_sha256") != sha(
        Path(meta["split_dir"]) / "source-dimensions.json"
    ):
        raise ValueError("Native source dimensions changed")
    parents = load_train(Path(meta["split_dir"]), meta["split_manifest_sha256"])
    if sha_text(parents) != meta["train_reference_sha256"]:
        raise ValueError("Crop TRAIN parent reference changed")
    from plate_recognition.training.data.disk_rows import DiskRows

    rows = DiskRows.from_jsonl(records, meta["records_sha256"])
    if len(rows) != meta["count"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Crop count/IDs changed")
    if meta["classes"] != list(COLORS) or meta["vocabulary"] != list(ORDINARY_VOCABULARY):
        raise ValueError("Final crop classes/vocabulary changed")
    verify_real_coverage(Path(meta["split_dir"]), iter_rows(records))
    _VERIFIED_RELEASE = (cache_key, (dict(meta), rows, parents))
    return meta, rows, parents
