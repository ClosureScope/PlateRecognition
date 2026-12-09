"""Relocatable pipeline mechanics on tiny synthetic source images, not a quality run."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from plate_recognition.training.data import ocr_synthetic, raw_scope, split_raw
from plate_recognition.training.data.artifacts import sha, write
from plate_recognition.training.recognition import runner
from plate_recognition.training.workflow.data import TaskDataset
from plate_recognition.training.workflow.jobs import build_jobs, check_job, validate_job
from plate_recognition.training.workflow.release import prepare
from plate_recognition.training.workflow.sampling import make_batches

ROOT = Path(__file__).parents[1]


@pytest.fixture
def prepared(tmp_path, monkeypatch, glyph_atlas):
    import shutil

    from plate_recognition.paths import location, split_directory

    roots = {
        "ccpd": tmp_path / "photos-a/author-scenes",
        "ccpd-green": tmp_path / "different-device/green-originals",
        "crpd": tmp_path / "third-mount/labeled-scenes",
    }
    work = tmp_path / "generated-workspace"
    deployment_path = tmp_path / "deployment.json"
    deployment_path.write_text(
        json.dumps(
            dict(
                datasets={k: str(v) for k, v in roots.items()},
                workspace=str(work),
            )
        )
    )
    monkeypatch.setenv("PLATE_PATHS_CONFIG", str(deployment_path))
    config_dir = work / "fixture-configs"
    config_dir.mkdir(parents=True)
    # Public glyphs are a provisioned application asset, not another user path.
    destination = location("glyph_atlas")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(glyph_atlas, destination)
    for root in roots.values():
        root.mkdir(parents=True)
    for i in range(12):
        indices = [23, 2, 1, 2, 3, i // 10, i % 10]
        name = "001-0_0-2&2_80&30-80&30_2&30_2&2_80&2-"
        name += "_".join(map(str, indices)) + "-0-0.png"
        Image.fromarray(
            np.random.default_rng(1000 + i).integers(0, 256, (40, 92, 3), dtype=np.uint8)
        ).save(roots["ccpd"] / name)
    for kind, count in [(0, 24), (1, 6)]:
        for i in range(count):
            relative = f"images/{kind}-{i}.png"
            image = roots["crpd"] / relative
            image.parent.mkdir(exist_ok=True)
            Image.fromarray(
                np.random.default_rng(2000 + kind * 100 + i).integers(
                    0, 256, (38, 90, 3), dtype=np.uint8
                )
            ).save(image)
            label = roots["crpd"] / f"labels/{kind}-{i}.txt"
            label.parent.mkdir(exist_ok=True)
            label.write_text(f"2 2 80 2 80 30 2 30 {kind} 京A{kind}{i:04d}\n")
    for i in range(24):
        indices = [0, 1, 1, 2, 3, 4, i // 10, i % 10]
        name = "001-0_0-2&2_80&30-80&30_2&30_2&2_80&2-"
        name += "_".join(map(str, indices)) + "-0-0.png"
        Image.fromarray(
            np.random.default_rng(3000 + i).integers(0, 256, (39, 91, 3), dtype=np.uint8)
        ).save(roots["ccpd-green"] / name)
    audit = location("audit")
    raw_scope.run(roots, audit)
    split = split_directory()
    split_raw.build(audit, split)
    pin = sha(split / "manifest.json")
    originals = split_raw.read_rows(split / "all.jsonl")
    test_paths = {str(roots[r["dataset"]] / r["path"]) for r in originals if r["split"] == "test"}
    original_open = Image.open

    def no_test_pixels(path, *args, **kwargs):
        assert str(path) not in test_paths, "TEST pixels must never be decoded"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Image, "open", no_test_pixels)
    crops = location("crops")
    prepare(split, roots, crops, pin, mechanics_fixture=True)
    config = json.loads((ROOT / "configs/ocr-synthetic.json").read_text())
    config.update(
        province_floor=1, letter_floor=1, digit_targets={}, A_target=1, real_province_caps={}
    )
    config_path = config_dir / "ocr-config.json"
    write(config_path, config)
    pool = location("ocr_pool")
    ocr_synthetic.generate(config_path, split, pin, pool)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "verify_pool", ROOT / "scripts/data/verify_ocr_reproduction.py"
    )
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    verifier.verify(config_path, split, pin, pool)
    recipe = json.loads((ROOT / "configs/training.json").read_text())
    recipe["data"]["split"] = str(split / "manifest.json")
    recipe["device"], recipe["threads"] = "cpu", 1

    recipe["ocr"].update(
        batch_size=2,
        physical_batch_size=2,
        accumulation=1,
        loader_workers=0,
        validation_workers=0,
        pin_memory=False,
        compact_metadata=False,
    )
    recipe["ocr"]["synthetic_generation"]["config"] = str(config_path)
    recipe["ocr"]["fixed_pool_sampling"]["province_parents"] = config["real_province_caps"]
    control = json.loads((ROOT / "configs/training-control.json").read_text())
    for task in ("ocr",):
        control[task]["real"].update(max_epochs=3, min_epochs=1)
    control_path = config_dir / "control.json"
    write(control_path, control)
    recipe["training_control"] = str(control_path)
    recipe_path = config_dir / "recipe.json"
    write(recipe_path, recipe)
    jobs = location("jobs")
    summary = build_jobs(
        recipe_path,
        crops,
        sha(crops / "manifest.json"),
        jobs,
        location("runs"),
        pool=pool,
        pool_sha256=sha(pool / "manifest.json"),
        mechanics_fixture=True,
    )
    return dict(
        root=work,
        roots=roots,
        split=split,
        crops=crops,
        pool=pool,
        jobs=jobs,
        summary=summary,
        recipe=recipe_path,
        deployment=deployment_path,
    )


def compiled(prepared):
    return json.loads((prepared["jobs"] / "ocr-svtr.json").read_text())


def test_prepare_and_stateful_sampling(prepared):
    assert set(prepared["summary"]["jobs"]) == {"ocr-svtr"}
    job = compiled(prepared)
    assert check_job(job)["pixels_read"] is False
    sampler = make_batches(TaskDataset(job, "train"), job)
    sampler.epoch = 2
    first = list(sampler)
    child = make_batches(TaskDataset(job, "train"), job)
    child.load_state_dict(sampler.state_dict())
    assert list(child) == first
    for arch in ["crnn", "cnn-transformer"]:
        wrong = dict(job, architecture=arch)
        with pytest.raises(ValueError):
            validate_job(wrong)


class TinyCTC(torch.nn.Module):
    # Mechanics stand-in only; actual NativeSVTR forward/backward is tested separately.
    def __init__(self, classes):
        super().__init__()
        self.head = torch.nn.Linear(3, classes)

    def forward(self, images, sizes):
        v = images.mean(2).transpose(1, 2)
        return self.head(v).log_softmax(-1).transpose(0, 1), sizes[:, 0]


def test_training_resume_preserves_parent_and_steps(prepared, monkeypatch):
    monkeypatch.setattr(runner, "build_native", lambda arch, classes: TinyCTC(classes))
    job = compiled(prepared)
    parent = prepared["root"] / "parent"
    job["output"] = str(parent)
    runner.run_job(job, stop_after_epoch=1)
    pin = sha(parent / "recovery.pt")
    before = {p.name: sha(p) for p in parent.iterdir() if p.is_file()}
    child = prepared["root"] / "child"
    job["output"] = str(child)
    runner.run_job(job, resume=parent / "recovery.pt", parent_sha256=pin, stop_after_epoch=2)
    assert before == {p.name: sha(p) for p in parent.iterdir() if p.is_file()}
    a = torch.load(parent / "recovery.pt", map_location="cpu", weights_only=False)
    b = torch.load(child / "recovery.pt", map_location="cpu", weights_only=False)
    assert a["epoch"] == 1 and b["epoch"] == 2
    assert b["global_step"] > a["global_step"]
    assert b["optimizer"] and b["sampling_state"]["epoch"] == 2
    assert (child / "best.pt").exists()
    # Finish the same current job and reject attempts to continue a completed stage.
    completed = prepared["root"] / "completed"
    job["output"] = str(completed)
    runner.run_job(job, resume=child / "recovery.pt", parent_sha256=sha(child / "recovery.pt"))
    selection = json.loads((completed / "selection.json").read_text())
    assert selection["selected_checkpoint"] == "best.pt" and selection["restored_best"]
    job["output"] = str(prepared["root"] / "invalid-continuation")
    with pytest.raises(ValueError, match="already completed"):
        runner.run_job(
            job, resume=completed / "recovery.pt", parent_sha256=sha(completed / "recovery.pt")
        )


def test_actual_svtr_forward_backward():
    from plate_recognition.recognition.sequence.native import build_native

    torch.set_num_threads(1)
    model = build_native("svtr", 66)
    values, lengths = model(torch.randn(1, 3, 16, 64), torch.tensor([[64, 16]]))
    loss = torch.nn.functional.ctc_loss(values, torch.tensor([1, 2, 3]), lengths, torch.tensor([3]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_move_data_then_load_crops_jobs_detector_and_resume_training(prepared, monkeypatch):
    from plate_recognition.paths import location, read_json
    from plate_recognition.training.detector.native.release import SceneConsumer, prepare_release

    monkeypatch.setattr(runner, "build_native", lambda arch, classes: TinyCTC(classes))
    base = prepared["root"]
    selected = prepare_release(
        prepared["split"],
        prepared["roots"],
        location("detector"),
        sha(prepared["split"] / "manifest.json"),
    )
    job = compiled(prepared)
    job["output"] = str(base / "parent")
    runner.run_job(job, stop_after_epoch=1)
    parent_pin = sha(base / "parent/recovery.pt")
    files = [
        prepared["jobs"] / "ocr-svtr.json",
        prepared["crops"] / "manifest.json",
        selected,
        location("detector") / "samples.jsonl",
        base / "parent/config.json",
    ]
    before = {p.relative_to(base): sha(p) for p in files}
    for p in files:
        assert str(base) not in p.read_text(), p
    moved = base.with_name(base.name + "-moved")
    base.rename(moved)
    config = json.loads(prepared["deployment"].read_text())
    config["workspace"] = str(moved)
    prepared["deployment"].write_text(json.dumps(config))
    for relative, digest in before.items():
        assert sha(moved / relative) == digest
    job = read_json(location("jobs") / "ocr-svtr.json")
    assert check_job(job)["pixels_read"] is False
    assert len(TaskDataset(job, "validation")) > 0
    detector = SceneConsumer(location("detector") / "selected.json", "train")
    assert detector.source(0).size > 0
    job["output"] = str(moved / "child")
    runner.run_job(
        job, resume=moved / "parent/recovery.pt", parent_sha256=parent_pin, stop_after_epoch=2
    )
    state = torch.load(moved / "child/recovery.pt", map_location="cpu", weights_only=False)
    assert state["epoch"] == 2
    assert sha(moved / "parent/recovery.pt") == parent_pin


def test_metrics_separate_detection_and_ocr():
    from plate_recognition.evaluation.localization import module_localization
    from plate_recognition.evaluation.matching import match
    from plate_recognition.evaluation.metrics import normalize, summarize_text

    quad = [[1, 1], [10, 1], [10, 5], [1, 5]]
    truth = [dict(text="京A12345", quad=quad)]
    predictions = [dict(text="京A12345", quad=quad, score=0.9)]
    records = [
        dict(
            id="one",
            truth=truth,
            predictions=predictions,
            failures=[],
            gt_crops=[dict(truth="京A12345", text="京A12345")],
        )
    ]
    assert normalize("京 A·123-45.") == "京A12345"
    loc = module_localization(records, match, native=True)
    assert loc["ap"]["bbox"]["ap50_95"] == 1
    assert summarize_text(records)["e2e_exact_recall"] == 1
    records[0]["predictions"] = []
    assert summarize_text(records)["e2e_exact_recall"] == 0
    assert summarize_text(records)["gt_exact"] == 1


@pytest.mark.parametrize("split", ["val", "test"])
def test_evaluation_resume_and_truth_identity(prepared, split):
    from plate_recognition.evaluation.runner import run

    weights = prepared["root"] / "stub.pt"
    weights.write_bytes(b"fixture-only-no-neural-model")
    manifest = prepared["root"] / "assets.json"
    write(manifest, {key: dict(sha256=sha(weights)) for key in ["yolo", "svtr"]})

    class Detector:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, bgr):
            return [dict(quad=[[2, 2], [80, 2], [80, 30], [2, 30]], score=0.9, bbox=[2, 2, 81, 31])]

    phases = []

    class Reader:
        def __init__(self, checkpoint, device, phase):
            phases.append(phase)

        def __call__(self, rgb):
            return "京B00000"

    args = SimpleNamespace(
        split=split,
        allow_test=split == "test",
        split_dir=prepared["split"],
        split_sha256=sha(prepared["split"] / "manifest.json"),
        assets=manifest,
        yolo=weights,
        svtr=weights,
        limit=2,
        device="cpu",
        precision="fp32",
        resume=False,
        output=prepared["root"] / "evaluation",
    )
    a = run(args, Detector, Reader)
    assert a["diagnostic"] is True and a["scenes"] == 2
    assert phases == [split]
    assert a["ocr_input_policy"]["rescale"] == (split == "test")
    protocol = json.loads((args.output / "protocol.json").read_text())
    assert protocol["ocr_input_policy"] == a["ocr_input_policy"]
    args.resume = True
    b = run(args, Detector, Reader)
    assert a == b
    path = args.output / "records.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["truth"][0]["text"] = "changed"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    with pytest.raises(ValueError, match="truth differs"):
        run(args, Detector, Reader)


def test_independent_mounts_only_paths_json_changes(prepared, monkeypatch):
    """Move all three original sources and the owned workspace independently."""
    import importlib.util

    from plate_recognition.paths import dataset_roots, location, read_json, split_directory
    from plate_recognition.training.detector.native.release import SceneConsumer, prepare_release

    base = prepared["root"]
    monkeypatch.setattr(runner, "build_native", lambda arch, classes: TinyCTC(classes))
    selected = prepare_release(
        prepared["split"],
        prepared["roots"],
        location("detector"),
        sha(prepared["split"] / "manifest.json"),
    )
    job = read_json(location("jobs") / "ocr-svtr.json")
    runner.run_job(job, stop_after_epoch=1)
    parent = location("runs") / "ocr-svtr"
    parent_pin = sha(parent / "recovery.pt")
    watched = [
        location("jobs") / "ocr-svtr.json",
        location("crops") / "manifest.json",
        selected,
        location("detector") / "samples.jsonl",
        location("ocr_pool") / "manifest.json",
        location("ocr_pool") / "config.json",
        parent / "config.json",
    ]
    before = {p.relative_to(base): sha(p) for p in watched}
    for p in watched:
        assert str(base) not in p.read_text(), p
    deployment = json.loads(prepared["deployment"].read_text())
    for index, (name, original) in enumerate(prepared["roots"].items()):
        moved = base.parent / f"independent-source-{index}/arbitrary-folder"
        moved.parent.mkdir()
        original.rename(moved)
        deployment["datasets"][name] = str(moved)
    moved_work = base.parent / "output-device/owned-artifacts"
    moved_work.parent.mkdir()
    base.rename(moved_work)
    deployment["workspace"] = str(moved_work)
    prepared["deployment"].write_text(json.dumps(deployment))
    for relative, digest in before.items():
        assert sha(moved_work / relative) == digest
    job = read_json(location("jobs") / "ocr-svtr.json")
    assert check_job(job)["pixels_read"] is False
    data = TaskDataset(job, "train")
    assert data[0][0].size > 0
    detector = SceneConsumer(location("detector") / "selected.json", "train")
    assert detector.source(0).size > 0
    assert all(p.is_dir() for p in dataset_roots().values())
    spec = importlib.util.spec_from_file_location(
        "moved_ocr_replay", ROOT / "scripts/data/verify_ocr_reproduction.py"
    )
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    verifier.verify(
        moved_work / "fixture-configs/ocr-config.json",
        split_directory(),
        sha(split_directory() / "manifest.json"),
        location("ocr_pool"),
    )
    parent = location("runs") / "ocr-svtr"
    job["output"] = str(location("runs") / "child")
    runner.run_job(job, resume=parent / "recovery.pt", parent_sha256=parent_pin, stop_after_epoch=2)
    assert sha(parent / "recovery.pt") == parent_pin
    state = torch.load(
        location("runs") / "child/recovery.pt", map_location="cpu", weights_only=False
    )
    assert state["epoch"] == 2
    for relative, digest in before.items():
        assert sha(moved_work / relative) == digest
    base = moved_work

    from plate_recognition.evaluation.runner import run as evaluate

    weight = base / "fixture-weight.pt"
    weight.write_bytes(b"mechanics-only")
    assets = base / "fixture-assets.json"
    assets.write_text(json.dumps({k: {"sha256": sha(weight)} for k in ("yolo", "svtr")}))

    class Detector:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, image):
            return []

    class Reader:
        def __init__(self, *args):
            pass

        def __call__(self, image):
            return ""

    evaluate(
        SimpleNamespace(
            split="val",
            allow_test=False,
            split_dir=split_directory(),
            split_sha256=sha(split_directory() / "manifest.json"),
            assets=assets,
            yolo=weight,
            svtr=weight,
            limit=2,
            resume=False,
            output=base / "moved-eval",
            device="cpu",
            precision="fp32",
        ),
        detector_factory=Detector,
        reader_factory=Reader,
    )


def test_color_job_train_resume_and_independent_evaluation(prepared):
    """Color needs no OCR pool, resumes its exact quotas, and has its own VAL scores."""
    from plate_recognition.evaluation.runner import run as evaluate
    from plate_recognition.paths import read_json

    recipe = read_json(prepared["recipe"])
    recipe["classification"].update(
        batch_size=4,
        physical_batch_size=4,
        loader_workers=0,
        validation_workers=0,
        pin_memory=False,
        compact_metadata=True,
    )
    control_path = Path(recipe["training_control"])
    control = read_json(control_path)
    control["color"]["real"].update(max_epochs=3, min_epochs=1)
    write(control_path, control)
    write(prepared["recipe"], recipe)
    jobs = prepared["root"] / "color-jobs"
    summary = build_jobs(
        prepared["recipe"],
        prepared["crops"],
        sha(prepared["crops"] / "manifest.json"),
        jobs,
        prepared["root"] / "color-runs",
        task="color",
        mechanics_fixture=True,
    )
    assert set(summary["jobs"]) == {"color"}
    job = read_json(jobs / "color.json")
    assert "ocr_pool" not in job["final_data"] and not job["dynamic_synthetic"]
    preflight = check_job(job)
    counts = preflight["first_epoch_sampling"]["color_counts"]
    assert set(counts) == {"blue", "green", "yellow"} and len(set(counts.values())) == 1
    parent = prepared["root"] / "color-parent"
    job["output"] = str(parent)
    runner.run_job(job, stop_after_epoch=1)
    pin = sha(parent / "recovery.pt")
    before = {p.name: sha(p) for p in parent.iterdir() if p.is_file()}
    child = prepared["root"] / "color-child"
    job["output"] = str(child)
    runner.run_job(job, resume=parent / "recovery.pt", parent_sha256=pin, stop_after_epoch=2)
    state = torch.load(child / "recovery.pt", map_location="cpu", weights_only=False)
    assert state["epoch"] == state["color_sampling_state"]["epoch"] == 2
    assert state["config"]["color_classes"] == ["blue", "green", "yellow"]
    assert before == {p.name: sha(p) for p in parent.iterdir() if p.is_file()}
    assert (child / "validation-breakdown.jsonl").exists()

    class Detector:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, image):
            return [dict(quad=[[2, 2], [80, 2], [80, 30], [2, 30]], score=0.9)]

    class Reader:
        def __init__(self, *args):
            pass

        def __call__(self, image):
            raise ValueError("fixture OCR failure; Color must still run")

    weight = prepared["root"] / "stub.pt"
    weight.write_bytes(b"fixture-only")
    assets = prepared["root"] / "color-evaluation-assets.json"
    selected = child / "best.pt"
    write(
        assets,
        {
            "yolo": {"sha256": sha(weight)},
            "svtr": {"sha256": sha(weight)},
            "color": {"sha256": sha(selected)},
        },
    )
    args = SimpleNamespace(
        split="val",
        allow_test=False,
        split_dir=prepared["split"],
        split_sha256=sha(prepared["split"] / "manifest.json"),
        assets=assets,
        yolo=weight,
        svtr=weight,
        color=selected,
        limit=2,
        device="cpu",
        precision="fp32",
        resume=False,
        output=prepared["root"] / "color-evaluation",
    )
    result = evaluate(args, Detector, Reader)
    assert result["color"]["gt_targets"] > 0
    records = [
        json.loads(line) for line in (args.output / "records.jsonl").read_text().splitlines()
    ]
    for record in records:
        for prediction in record["predictions"]:
            assert prediction["ocr_error"] and prediction["color"] in counts
        for crop in record["gt_crops"]:
            assert crop["error"] and crop["color"] in counts
            assert crop["color_input"]["input_resize"] is False
    args.resume = True
    assert evaluate(args, Detector, Reader) == result

    from plate_recognition.evaluation.color import run as evaluate_color

    args.output = prepared["root"] / "color-only-evaluation"
    args.resume = False
    independent = evaluate_color(args)
    assert independent["metrics"]["gt_targets"] == result["color"]["gt_targets"]
    assert independent["metrics"]["gt_correct"] == result["color"]["gt_correct"]
    assert not any(key.startswith("e2e") for key in independent["metrics"])
    args.resume = True
    assert evaluate_color(args) == independent
