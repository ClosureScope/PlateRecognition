"""Four official inference-only baselines on the complete frozen final-v8 TEST."""

import argparse
import fcntl
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent / "baseline_support"))
from common import ROOT, paths, read, rows, sha, write  # noqa: E402
from protocol import build_protocol, freeze_protocol  # noqa: E402
from scoring import Scores  # noqa: E402


def cohort():
    # Frozen cohort contains historical absolute paths. Join by frozen sample ID
    # to recover the author's dataset-relative path, never by host path substrings.
    source = {r["id"]: r for r in rows(paths.split_directory() / "test.jsonl")}
    values = list(rows(paths.location("cohort") / "cohort.jsonl"))
    assert len(values) == 39128 and sum(len(r["truth"]) for r in values) == 39694
    assert len({r["id"] for r in values}) == len(values)
    roots = paths.dataset_roots()
    for row in values:
        scene = source[row["id"]]
        relative = scene["path"]
        path = (roots[scene["dataset"]] / relative).resolve()
        if Path(relative).is_absolute() or not path.is_relative_to(roots[scene["dataset"]]):
            raise ValueError("Source path escapes dataset root")
        row["path"] = str(path)
        for target in row["truth"]:
            target["crop_path"] = str(paths.location("gt_crops") / Path(target["crop_path"]).name)
    return values


def validate(data, output):
    reference = read(ROOT / "docs/raw-data-reference-v8.json")
    assert sha(paths.split_directory() / "manifest.json") == reference["split_manifest_sha256"]
    assert (
        sha(paths.split_directory() / "test.jsonl") == reference["split_files_sha256"]["test.jsonl"]
    )
    values = cohort()
    source = {r["id"]: r for r in rows(paths.split_directory() / "test.jsonl")}
    assert set(source) == {r["id"] for r in values}

    def check(row):
        s = source[row["id"]]
        assert row["sha256"] == s["sha256"] == sha(row["path"])
        assert row["dimensions"] == s["source_dimensions"]
        assert len(row["truth"]) == len(s["plates"])
        for t, p in zip(row["truth"], s["plates"], strict=True):
            assert t["text"] == p["text"] and t["color"] == p["color"]
            assert t["quad"] == p.get("quad", p.get("raw_quad"))
            assert sha(t["crop_path"]) == t["crop_sha256"]
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(check, values), 1):
            if i % 1000 == 0:
                print("verified", i, flush=True)
    write(
        output / "verification.json",
        dict(
            state="completed",
            scenes=len(values),
            targets=sum(len(r["truth"]) for r in values),
            test_sha256=sha(paths.split_directory() / "test.jsonl"),
            cohort_sha256=sha(paths.location("cohort") / "cohort.jsonl"),
            all_source_and_crop_hashes_verified=True,
            workspace=str(data),
        ),
    )


def run(args):
    import cv2
    import numpy as np
    from adapters import create
    from PIL import Image, ImageOps

    data = args.workspace.resolve()
    output = args.output.resolve()
    folder = output / args.model
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "worker.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verification = read(output / "verification.json")
    assert verification["state"] == "completed" and verification["workspace"] == str(data)
    assert verification["cohort_sha256"] == sha(paths.location("cohort") / "cohort.jsonl")
    assert verification["test_sha256"] == sha(paths.split_directory() / "test.jsonl")
    values = cohort()
    registry = read(ROOT / "configs/baselines.json")
    spec = registry[args.model]
    ocr = spec["type"] == "ocr"
    assets = args.assets_root.resolve()
    protocol = build_protocol(args.model, verification, registry, assets)
    freeze_protocol(folder, protocol)
    scores = Scores(ocr)
    path = folder / "predictions.jsonl"
    done = set()
    index = {r["id"]: r for r in values}
    if path.exists():
        for r in rows(path):
            assert r["id"] in index and r["id"] not in done
            assert r["source_sha256"] == index[r["id"]]["sha256"]
            scores.add(index[r["id"]], r)
            done.add(r["id"])
    from setup_baselines import verify_assets

    verify_assets(assets)
    engine = create(args.model, assets)
    write(folder / "runtime.json", engine.identity)
    started = time.time()

    def save(state):
        write(
            folder / "summary.json",
            dict(
                model=args.model,
                type=spec["type"],
                state=state,
                split="test",
                expected_scenes=len(values),
                processed_scenes=len(done),
                spec=spec,
                metrics=scores.result(),
                policy=registry["policy"],
                cohort_sha256=verification["cohort_sha256"],
            ),
        )

    def image(path):
        with Image.open(path) as im:
            return cv2.cvtColor(
                np.asarray(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR
            )

    with path.open("a", buffering=1) as stream:
        for row in values:
            if row["id"] in done:
                continue
            begin = time.perf_counter()
            record = dict(
                id=row["id"], source_sha256=row["sha256"], predictions=[], crops=[], error=None
            )
            if ocr:
                for t in row["truth"]:
                    p = dict(text="", error=None, crop_sha256=t["crop_sha256"])
                    try:
                        p["text"] = engine.recognize(image(t["crop_path"]))
                    except Exception as exc:
                        p["error"] = repr(exc)
                    record["crops"].append(p)
            else:
                try:
                    record["predictions"] = (
                        engine.scene_path(row["path"])
                        if args.model == "easypr"
                        else engine.scene(image(row["path"]))
                    )
                except Exception as exc:
                    record["error"] = repr(exc)
            record["elapsed_seconds"] = time.perf_counter() - begin
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            scores.add(row, record)
            done.add(row["id"])
            if len(done) % 100 == 0:
                stream.flush()
                os.fsync(stream.fileno())
                save("running")
                print(
                    args.model,
                    len(done),
                    "/",
                    len(values),
                    "seconds",
                    round(time.time() - started, 1),
                    flush=True,
                )
        stream.flush()
        os.fsync(stream.fileno())
    save("completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "check", "run", "summarize"])
    parser.add_argument(
        "--allow-test", action="store_true", help="Required explicit gate for real TEST inference"
    )
    parser.add_argument("--model", choices=["hyperlpr3", "ppvehicle", "easypr", "nvidia"])
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("FLAGS_enable_pir_api", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if args.paths:
        paths.select_configuration(args.paths)
    args.workspace = paths.workspace()
    args.assets_root = (
        paths.resolve(args.assets_root) if args.assets_root else paths.location("baseline_assets")
    )
    args.output = paths.resolve(args.output) if args.output else paths.location("baseline_runs")
    if args.action == "prepare":
        from cohort import prepare

        prepare()
        validate(args.workspace.resolve(), args.output.resolve())
    elif args.action == "verify":
        validate(args.workspace.resolve(), args.output.resolve())
    elif args.action == "check":
        if not args.model:
            parser.error("--model required")
        import tempfile

        import cv2
        import numpy as np
        from adapters import create

        engine = create(args.model, args.assets_root.resolve())
        blank = np.zeros((720, 1280, 3), np.uint8)
        if args.model == "nvidia":
            result = engine.recognize(blank[:48, :96])
        elif args.model == "easypr":
            with tempfile.TemporaryDirectory(prefix="baseline-blank-") as temp:
                path = Path(temp) / "blank.png"
                cv2.imwrite(str(path), blank)
                result = engine.scene_path(path)
            engine.process.terminate()
            engine.process.wait(timeout=10)
        elif args.model == "ppvehicle":
            result = dict(
                scene=engine.scene(blank),
                plate_detector_outputs=len(engine.detector.predict_image([blank])[0][0]),
                plate_recognizer=engine.recognize(blank[:48, :160]),
            )
        else:
            result = engine.scene(blank)
        print(
            json.dumps(
                dict(
                    state="ready",
                    model=args.model,
                    fixture="generated black image only; no TEST/VAL images",
                    output=result,
                    runtime=engine.identity,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.action == "run":
        if not args.allow_test:
            parser.error(
                "Real TEST inference requires --allow-test; preparation/check never runs TEST"
            )
        if not args.model:
            parser.error("--model required")
        run(args)
    else:
        for name in ["hyperlpr3", "ppvehicle", "easypr", "nvidia"]:
            p = args.output / name / "summary.json"
            print(
                name,
                json.dumps(read(p) if p.exists() else {"state": "not_run"}, ensure_ascii=False),
            )
