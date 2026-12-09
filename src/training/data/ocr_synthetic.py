"""Fresh TRAIN-only OCR frequency balancing and reproducible ordinary plate synthesis."""

import argparse
import csv
import io
import json
import math
import platform
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np
import PIL

from plate_recognition.paths import location, read_json, reference, resolve, split_directory
from plate_recognition.recognition.sequence.native import ORDINARY_VOCABULARY
from plate_recognition.training.data.artifacts import ROOT, sha, write
from plate_recognition.training.data.ocr_planning import (
    POLICY,
    STYLES,
    NativeGrids,
    expanded_items,
    labels,
    select_real,
    valid_real_text,
    valid_text,
)
from plate_recognition.training.data.split_raw import (
    ALGORITHM,
    FILTER_POLICY,
    audit,
    digest,
    iter_rows,
)
from plate_recognition.training.data.split_raw import (
    read_rows as read_rows,
)
from plate_recognition.training.recognition.rendering import Renderer
from plate_recognition.training.synthesis.synthetic import PROVINCES


def load_train(split_dir, expected_sha):
    """No historical fallback; authenticate all split metadata, count TRAIN only."""
    path = split_dir / "manifest.json"
    if sha(path) != expected_sha:
        raise ValueError("Fresh split manifest hash mismatch")
    manifest = json.loads(path.read_text())
    if (
        manifest["schema"] != "raw-ordinary-split-1"
        or manifest["algorithm"] != ALGORITHM
        or manifest.get("filter_policy") != FILTER_POLICY
        or manifest["manual_exclusions_used"] is not False
    ):
        raise ValueError("Expected fresh ordinary raw split")
    if digest(iter_rows(split_dir / "all.jsonl")) != manifest["records_sha256"]:
        raise ValueError("Split records changed")
    audit(iter_rows(split_dir / "all.jsonl"))
    for split in ("train", "val", "test"):
        expected = (r for r in iter_rows(split_dir / "all.jsonl") if r["split"] == split)
        if any(a != b for a, b in zip_longest(iter_rows(split_dir / f"{split}.jsonl"), expected)):
            raise ValueError(f"Split membership changed: {split}")
    dimension_path = split_dir / "source-dimensions.json"
    dimension_cache = json.loads(dimension_path.read_text()) if dimension_path.exists() else None
    if dimension_cache and dimension_cache.get("split_manifest_sha256") != expected_sha:
        raise ValueError("Native source dimensions belong to another split")
    parents = []
    for scene in iter_rows(split_dir / "train.jsonl"):
        if scene.get("exclude_reasons"):
            raise ValueError("Excluded scene in split")
        if scene["split"] != "train":
            continue
        for index, plate in enumerate(scene["plates"]):
            text = plate["text"]
            if not plate.get("text_known", True) or not valid_real_text(text):
                raise ValueError(f"TRAIN OCR label needs explicit admission: {scene['id']} {text}")
            color = plate["color"]
            layout = plate["layout"]
            style = f"{color}:{layout}"
            if style not in STYLES:
                raise ValueError(f"Unsupported TRAIN style: {style}")
            q = plate.get("quad", plate.get("raw_quad"))
            if not q or len(q) != 4:
                raise ValueError("Missing native geometry")
            # Geometric perimeter ordering, matching the detector adapter. Some
            # author filenames list the same four corners in a crossed order.
            # Preserve every coordinate; never remove or move a source corner.
            q = np.asarray(q, dtype=float)
            if q.shape != (4, 2) or not np.isfinite(q).all():
                raise ValueError("Invalid native geometry")
            if dimension_cache is not None:
                from plate_recognition.training.data.native_geometry import crop_geometry

                source_sha, width, height = dimension_cache["scenes"][scene["id"]]
                if source_sha != scene["sha256"]:
                    raise ValueError("Native source dimensions identity differs from split")
                dims = crop_geometry(q, width, height)["dimensions"]
                parents.append(
                    dict(
                        id=f"{scene['id']}:plate-{index:03d}",
                        text=text,
                        style=style,
                        dimensions=dims,
                    )
                )
                continue
            center = q.mean(axis=0)
            q = q[np.argsort(np.arctan2(q[:, 1] - center[1], q[:, 0] - center[0]))]
            q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
            edges_xy = np.roll(q, -1, axis=0) - q
            crosses = edges_xy[:, 0] * np.roll(edges_xy[:, 1], -1) - edges_xy[:, 1] * np.roll(
                edges_xy[:, 0], -1
            )
            if np.all(crosses < 0):
                q = q[[0, 3, 2, 1]]
            elif not np.all(crosses > 0):
                raise ValueError("Nonconvex native geometry")
            edges = [math.dist(q[i], q[(i + 1) % 4]) for i in range(4)]
            dims = [1 + math.ceil(max(edges[0::2])), 1 + math.ceil(max(edges[1::2]))]
            if min(dims) < 2:
                raise ValueError("Invalid native geometry")
            parents.append(
                dict(id=f"{scene['id']}:plate-{index:03d}", text=text, style=style, dimensions=dims)
            )
    if not parents:
        raise ValueError("Empty TRAIN OCR membership")
    return sorted(parents, key=lambda r: r["id"])


def source_hashes():
    names = [
        "src/paths.py",
        "src/training/data/ocr_synthetic.py",
        "src/training/data/ocr_planning.py",
        "src/training/data/ocr_sampling.py",
        "src/training/data/artifacts.py",
        "src/training/data/split_raw.py",
        "src/training/data/native_geometry.py",
        "src/preprocessing/native_geometry.py",
        "src/training/data/journal.py",
        "src/training/recognition/rendering.py",
        "src/training/synthesis/glyph_atlas.py",
        "src/training/synthesis/synthetic.py",
        "src/detection/geometry.py",
        "src/recognition/sequence/native.py",
        "scripts/data/generate_ocr_synthetic.py",
        "scripts/data/verify_ocr_reproduction.py",
    ]
    return {name: sha(ROOT / name) for name in names}


def generation_config(path):
    config = read_json(path)
    if config["schema"] != POLICY or config["input_resize"] is not False:
        raise ValueError("Unsupported ordinary OCR generation policy")
    if type(config.get("pool_multiplier")) is not int or config["pool_multiplier"] != 5:
        raise ValueError("Expected exactly five fixed candidates per reference parent")
    if (
        config["lengths"] != [7, 8]
        or tuple(config["styles"]) != STYLES
        or config["repeated_characters_allowed"] is not True
        or config["duplicate_texts_allowed"] is not True
    ):
        raise ValueError("Expected randomized 7/8-character single-row OCR with repetition allowed")
    if config.get("layout_randomization") is not True:
        raise ValueError("Frozen tail pool retains randomized spacing and margins")
    if config["generation_augmentation"] is not False:
        raise ValueError("Fixed pool is clean; training augmentation remains separate")
    floor_keys = ("province_floor", "letter_floor")
    if any(type(config[k]) is not int or config[k] < 1 for k in floor_keys):
        raise ValueError("Frequency floors must be positive integers")
    if any(type(v) is not int or v < 1 for v in config["real_province_caps"].values()):
        raise ValueError("Province caps must be positive integers")
    if set(config["real_province_caps"]) - set(PROVINCES):
        raise ValueError("Province caps contain unsupported characters")
    if (
        type(config["seed"]) is not int
        or type(config["A_target"]) is not int
        or config["A_target"] < 0
    ):
        raise ValueError("Expected integer seed and nonnegative A target")
    return config


def render_parent(renderer, item, seed, index, output):
    """Publish one current single-row parent atomically; never create derived row crops."""
    image, metadata = renderer.render(item, seed)
    if metadata["degradation"]["policy"] != "clean":
        raise ValueError("Fixed pool must contain clean unaugmented images")
    if metadata.get("layout_randomization") is not True:
        raise ValueError("Expected randomized baseline spacing and margins")
    if len(item["rows"]) != 1 or len(metadata["row_boxes"]) != 1:
        raise ValueError("Current OCR synthesis requires exactly one row")
    identifier = f"final-ocr-{index:06d}"
    relative = f"images/{identifier}.png"
    temporary = (output / relative).with_suffix(".partial")
    image.save(temporary, format="PNG")
    temporary.replace(output / relative)
    box = metadata["row_boxes"][0]
    return dict(
        id=f"{identifier}-r0",
        parent_plate_id=identifier,
        task="line_ocr",
        split="train",
        synthetic=True,
        synthetic_family_id=item["synthetic_family_id"],
        synthetic_replica=item["synthetic_replica"],
        path=relative,
        sha256=sha(output / relative),
        parent_path=relative,
        plate_text=item["text"],
        text=item["rows"][0],
        parent_row_texts=item["rows"],
        row_count=1,
        row_index=0,
        row_loss_weight=1.0,
        color_family=item["color"],
        stage="rule_compliant",
        template=item["template"],
        seed=seed,
        source_dimensions=list(image.size),
        crop_dimensions=list(image.crop(box).size),
        valid_content_dimensions=list(image.crop(box).size),
        model_input_dimensions=None,
        parent_row_box=box,
        render_metadata=metadata,
        generation_augmentation=False,
    )


def generate(config_path, split_dir, expected_sha, output, *, resume=False):
    config_path, split_dir, output = map(resolve, (config_path, split_dir, output))
    config = generation_config(config_path)
    sources = source_hashes()
    initial_config_sha = sha(config_path)
    parents = load_train(split_dir, expected_sha)
    selected, feasibility = select_real(parents, config)
    original = Counter("".join(p["text"] for p in parents))
    real = Counter("".join(parents[i]["text"] for i in selected))
    texts, counts = labels(real, config)
    if any(not valid_text(text) for text in texts):
        raise ValueError("Generated unsupported ordinary OCR label")
    renderer = Renderer(config["fonts"], NativeGrids(parents))
    atlas = config["fonts"]["selected_atlas"]
    atlas_path = Path(atlas["path"])
    font_files = [atlas_path, Path(atlas["license_path"])]
    font_files += [
        atlas_path.parent / r["path"] for r in json.loads(atlas_path.read_text())["files"]
    ]
    font_hashes = {reference(p): sha(p) for p in font_files}
    # Preflight every target before creating output. Style and render RNG are
    # independent of label allocation; no identity-based retries or rejection.
    items = expanded_items(texts, config)
    for item, seed in items:
        renderer.grids.sample(item, seed)
    from plate_recognition.training.data.journal import atomic_json, recover_lines

    dimension_path = split_dir / "source-dimensions.json"
    identity = dict(
        config_sha256=initial_config_sha,
        split_sha256=expected_sha,
        source_sha256=sources,
        fonts=font_hashes,
        dimensions_sha256=sha(dimension_path) if dimension_path.exists() else None,
    )
    if output.exists():
        if not resume:
            raise FileExistsError("Pool exists; explicitly resume or choose fresh output")
        state = json.loads((output / "status.json").read_text())
        if state["state"] == "completed":
            result = json.loads((output / "manifest.json").read_text())
            if result.get("generation_identity") != identity:
                raise ValueError("OCR generation inputs changed")
            return result
        if state.get("identity") != identity:
            raise ValueError("OCR partial pool source/config/split changed")
    else:
        output.mkdir(parents=True)
        (output / "images").mkdir()
    atomic_json(
        output / "status.json", dict(state="building", identity=identity, training_started=False)
    )
    write(output / "config.json", config)
    write(output / "train-reference.json", parents)
    write(
        output / "real-selection.json",
        dict(parent_ids=[parents[i]["id"] for i in selected], feasibility=feasibility),
    )
    rows, image_hashes, completed = [], {}, 0
    journal_path = output / "render-journal.jsonl"
    for entry in recover_lines(journal_path):
        if entry["index"] != completed:
            raise ValueError("OCR render journal order changed")
        for row in entry["rows"]:
            if sha(output / row["path"]) != row["sha256"]:
                raise ValueError("Committed OCR image changed")
            rows.append(row)
            image_hashes[row["path"]] = row["sha256"]
        completed += 1
    print(f"OCR pool: resuming {completed}/{len(items)} rendered parents", flush=True)
    for i in range(completed, len(items)):
        item, seed = items[i]
        row_start = len(rows)
        row = render_parent(renderer, item, seed, i, output)
        rows.append(row)
        image_hashes[row["path"]] = row["sha256"]
        with journal_path.open("a", encoding="utf-8") as journal:
            journal.write(
                json.dumps(dict(index=i, rows=rows[row_start:]), ensure_ascii=False) + "\n"
            )
            journal.flush()
        if (i + 1) % 500 == 0:
            print(f"Rendered {i + 1}/{len(items)} OCR parents", flush=True)
    (output / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    )
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(
        [
            "character",
            "original_train",
            "selected_real",
            "synthetic",
            "mixed",
            "synthetic_full_pool",
        ]
    )
    for c in ORDINARY_VOCABULARY:
        writer.writerow([c, original[c], real[c], counts[c], real[c] + counts[c], 5 * counts[c]])
    (output / "character-frequency.csv").write_text(table.getvalue(), encoding="utf-8")
    if (
        sources != source_hashes()
        or sha(split_dir / "manifest.json") != expected_sha
        or sha(config_path) != initial_config_sha
        or any(sha(resolve(p)) != checksum for p, checksum in font_hashes.items())
    ):
        raise ValueError("Inputs/source changed during generation; retain partial output")
    files = [
        "render-journal.jsonl",
        "config.json",
        "train-reference.json",
        "real-selection.json",
        "records.jsonl",
        "character-frequency.csv",
    ]
    result = dict(
        generation_identity=identity,
        schema="final-ordinary-single-row-ocr-synthetic-pool-3",
        state="completed",
        seed=config["seed"],
        task="line_ocr",
        split="train",
        count=len(rows),
        parent_count=len(items),
        pool_multiplier=5,
        epoch_parent_count=len(texts),
        epoch_row_count=sum(len(item["rows"]) for item, _ in items[: len(texts)]),
        sampling_policy="one usage-aware candidate per family per epoch; complete sibling rows",
        vocabulary=list(ORDINARY_VOCABULARY),
        input_resize=False,
        generation_augmentation=False,
        duplicate_texts_allowed=True,
        repeated_characters_allowed=True,
        real_parent_count=len(selected),
        real_share=len(selected) / (len(selected) + len(texts)),
        lengths=dict(Counter(len(item["text"]) for item, _ in items)),
        styles=dict(Counter(f"{x['color']}:{len(x['rows'])}" for x, _ in items)),
        repeated_character_parents=sum(
            len(set(item["text"])) < len(item["text"]) for item, _ in items
        ),
        duplicate_text_count=len(items) - len({item["text"] for item, _ in items}),
        split_manifest_sha256=expected_sha,
        config_sha256=sha(config_path),
        source_sha256=sources,
        files_sha256={f: sha(output / f) for f in files},
        images_sha256=image_hashes,
        font_assets_sha256=font_hashes,
        locks_sha256={p: sha(ROOT / p) for p in ("uv.lock", "environments/cuda128/uv.lock")},
        software=dict(
            python=platform.python_version(), pillow=PIL.__version__, numpy=np.__version__
        ),
        ready_for_training=False,
        remaining_gate="Adapt fresh real crop release and verify actual training consumer",
        training_started=False,
        real_pixels_read=False,
    )
    atomic_json(output / "manifest.json", result)
    atomic_json(output / "status.json", dict(state="completed", training_started=False))
    # The journal is reproducible evidence and is included in the pool file set.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/ocr-synthetic.json")
    parser.add_argument("--split-dir", type=resolve, default=split_directory())
    parser.add_argument("--split-manifest-sha256", required=True)
    parser.add_argument("--output", type=resolve, default=location("ocr_pool"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = generate(
        args.config, args.split_dir, args.split_manifest_sha256, args.output, resume=args.resume
    )
    print(
        json.dumps(
            {k: result[k] for k in ("state", "count", "parent_count", "real_share")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
