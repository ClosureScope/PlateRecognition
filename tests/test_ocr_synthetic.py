"""Frequency balancing, replacement sampling and byte-exact fresh-split OCR reproduction."""

import json
from collections import Counter
from pathlib import Path

import pytest

from plate_recognition.training.data import ocr_synthetic as ocr
from plate_recognition.training.data.ocr_planning import ALNUM, LETTERS
from plate_recognition.training.data.split_raw import ALGORITHM, FILTER_POLICY, digest

ROOT = Path(__file__).parents[1]


def config():
    cfg = json.loads((ROOT / "configs/ocr-synthetic.json").read_text())
    return dict(
        cfg, real_province_caps={}, A_target=1, province_floor=1, letter_floor=1, digit_targets={}
    )


def split_fixture(root):
    root.mkdir()
    rows = []
    for i, style in enumerate(ocr.STYLES):
        color, layout = style.split(":")
        rows.append(
            dict(
                id=f"scene-{i}",
                sha256=str(i) * 64,
                group_id=str(i),
                split="train",
                exclude_reasons=[],
                plates=[
                    dict(
                        text=("京A12045" if i == 0 else f"京B12{i}45"),
                        color=color,
                        layout=layout,
                        quad=[[0, 0], [140, 0], [140, 80], [0, 80]],
                    )
                ],
            )
        )
    rows.append(
        dict(
            rows[0],
            id="val",
            sha256="f" * 64,
            group_id="val",
            split="val",
            plates=[dict(rows[0]["plates"][0], text="京C98765")],
        )
    )
    for name in ("all", "train", "val", "test"):
        selected = rows if name == "all" else [r for r in rows if r["split"] == name]
        (root / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected)
        )
    ocr.write(
        root / "manifest.json",
        dict(
            schema="raw-ordinary-split-1",
            algorithm=ALGORITHM,
            filter_policy=FILTER_POLICY,
            manual_exclusions_used=False,
            records_sha256=digest(rows),
        ),
    )
    return ocr.sha(root / "manifest.json")


def test_native_grid_accounts_for_repeated_ctc_steps():
    parents = [dict(id=s, style=s, dimensions=[60, 80]) for s in ocr.STYLES]
    grids = ocr.NativeGrids(parents)
    item = dict(text="京B111111", rows=["京B111111"], color="blue")
    assert grids.sample(item, 2607)[2]["required_ctc_width"] == 52
    for p in parents:
        p["dimensions"] = [40, 80]
    with pytest.raises(ValueError, match="CTC"):
        ocr.NativeGrids(parents).sample(item, 2607)


@pytest.mark.usefixtures("glyph_atlas")
def test_complete_generation_replays_bytes_and_accepts_duplicate_plates(tmp_path, monkeypatch):
    pinned = split_fixture(tmp_path / "split")
    cfg = config()
    cfg.update(province_floor=2, letter_floor=1)
    path = tmp_path / "config.json"
    ocr.write(path, cfg)
    parents = ocr.load_train(tmp_path / "split", pinned)
    assert len(parents) == 3  # VAL text and dimensions never enter frequency/grid pools.
    texts = ["京B111111"] * 40
    monkeypatch.setattr(ocr, "labels", lambda real, cfg: (texts, Counter("".join(texts))))
    first, second = tmp_path / "a", tmp_path / "b"
    result = ocr.generate(path, tmp_path / "split", pinned, first)
    assert result["duplicate_text_count"] == 199
    assert result["repeated_character_parents"] == 200
    assert result["parent_count"] == 5 * result["epoch_parent_count"] == 200
    assert result["count"] == 5 * result["epoch_row_count"]
    assert result["ready_for_training"] is False
    ocr.generate(path, tmp_path / "split", pinned, second)
    a = {str(p.relative_to(first)): p.read_bytes() for p in first.rglob("*") if p.is_file()}
    b = {str(p.relative_to(second)): p.read_bytes() for p in second.rglob("*") if p.is_file()}
    assert a == b
    rows = ocr.read_rows(first / "records.jsonl")
    assert {f"{r['color_family']}:{r['row_count']}" for r in rows} == {
        "blue:1",
        "green:1",
        "yellow:1",
    }
    assert all(
        r["crop_dimensions"][0]
        >= 4
        * (len(r["text"]) + sum(a == b for a, b in zip(r["text"], r["text"][1:], strict=False)))
        for r in rows
    )
    with pytest.raises(FileExistsError):
        ocr.generate(path, tmp_path / "split", pinned, first)
    with pytest.raises(ValueError, match="hash mismatch"):
        ocr.generate(path, tmp_path / "split", "0" * 64, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_no_silent_unknown_label_or_changed_train_admission(tmp_path):
    pinned = split_fixture(tmp_path / "split")
    p = tmp_path / "split/train.jsonl"
    p.write_text(p.read_text().replace("京B", "京O"))
    with pytest.raises(ValueError, match="membership changed"):
        ocr.load_train(tmp_path / "split", pinned)


def test_raw_reverse_winding_retains_width_and_height(tmp_path):
    pinned = split_fixture(tmp_path / "split")
    rows = ocr.read_rows(tmp_path / "split/all.jsonl")
    rows[0]["plates"][0]["raw_quad"] = [[0, 0], [0, 80], [140, 80], [140, 0]]
    del rows[0]["plates"][0]["quad"]
    for name in ("all", "train", "val", "test"):
        subset = rows if name == "all" else [r for r in rows if r["split"] == name]
        (tmp_path / f"split/{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in subset))
    path = tmp_path / "split/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["records_sha256"] = digest(rows)
    ocr.write(path, manifest)
    pinned = ocr.sha(path)
    assert ocr.load_train(tmp_path / "split", pinned)[0]["dimensions"] == [141, 81]


@pytest.mark.usefixtures("glyph_atlas")
def test_current_pool_end_to_end(tmp_path):
    pinned = split_fixture(tmp_path / "split")
    cfg = dict(config(), province_floor=2, letter_floor=1)
    path = tmp_path / "config.json"
    ocr.write(path, cfg)
    result = ocr.generate(path, tmp_path / "split", pinned, tmp_path / "pool")
    assert set(result["lengths"]) == {7, 8}
    assert result["parent_count"] > 0
    from plate_recognition.training.data.ocr_sampling import OCREpochSampler

    sampler = OCREpochSampler.from_pool(tmp_path / "pool", ocr.sha(tmp_path / "pool/manifest.json"))
    first = sampler.plan(1)
    initial = json.loads((tmp_path / "pool/real-selection.json").read_text())
    assert first["real_parent_ids"] == initial["parent_ids"]
    second = sampler.plan(2)
    assert len(first["synthetic_row_ids"]) == len(second["synthetic_row_ids"])
    assert first["synthetic_row_ids"] != second["synthetic_row_ids"]
    assert len(first["synthetic_row_ids"]) == result["epoch_row_count"]
    assert len(first["synthetic_parent_ids"]) == result["epoch_parent_count"]
    assert result["parent_count"] == 5 * result["epoch_parent_count"]
    plans = [first, second, *(sampler.plan(epoch) for epoch in range(3, 6))]
    actual = Counter()
    for plan in plans:
        assert plan["synthetic_row_count"] == result["epoch_row_count"]
        actual.update(plan["synthetic_character_counts"])
    pool_rows = ocr.read_rows(tmp_path / "pool/records.jsonl")
    pool_texts = {r["parent_plate_id"]: r["plate_text"] for r in pool_rows}
    assert actual == Counter("".join(pool_texts.values()))
    assert (
        len({p for plan in plans for p in plan["synthetic_parent_ids"]}) == result["parent_count"]
    )
    import csv

    with (tmp_path / "pool/character-frequency.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 65
    assert all(int(r["mixed"]) >= 2 for r in rows if r["character"] in ocr.PROVINCES)
    assert all(int(r["mixed"]) >= 1 for r in rows if r["character"] in LETTERS)
    assert next(int(r["mixed"]) for r in rows if r["character"] == "A") == 1
    assert all(int(r["synthetic_full_pool"]) == 5 * int(r["synthetic"]) for r in rows)
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "verify_ocr", ROOT / "scripts/data/verify_ocr_reproduction.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    receipt = module.verify(path, tmp_path / "split", pinned, tmp_path / "pool")
    assert receipt["independently_regenerated_parents"] == result["parent_count"]
    records = tmp_path / "pool/records.jsonl"
    records.write_text(records.read_text() + "\n")
    with pytest.raises(ValueError, match="reproduction differs"):
        module.verify(path, tmp_path / "split", pinned, tmp_path / "pool")


def test_fivefold_expansion_preserves_frequency_but_changes_combinations():
    import random

    rng = random.Random(2607)
    texts = [
        rng.choice(ocr.PROVINCES) + rng.choice(LETTERS) + "".join(rng.choices(ALNUM, k=5 + i % 2))
        for i in range(80)
    ]
    items = ocr.expanded_items(texts, config())
    assert len(items) == 5 * len(texts)
    reference = Counter("".join(texts))
    base = [item for item, _ in items[: len(texts)]]
    for replica in range(5):
        variants = [item for item, _ in items[replica * len(texts) : (replica + 1) * len(texts)]]
        assert Counter("".join(item["text"] for item in variants)) == reference
        assert [(i["color"], list(map(len, i["rows"]))) for i in variants] == [
            (i["color"], list(map(len, i["rows"]))) for i in base
        ]
        assert all(ocr.valid_text(item["text"]) for item in variants)
    assert any(item["text"] not in texts for item, _ in items[len(texts) :])


@pytest.mark.parametrize(
    "schema",
    [
        "ordinary-ocr-random-replacement-deficits-v2",
        "ordinary-single-row-ocr-random-replacement-deficits-v3",
    ],
)
def test_synthesis_refuses_multiple_rows_and_obsolete_config(tmp_path, schema):
    parents = [dict(id=s, style=s, dimensions=[140, 80]) for s in ocr.STYLES]
    with pytest.raises(ValueError, match="single-row"):
        ocr.NativeGrids(parents).sample(dict(text="京B12345", rows=["京B", "12345"]), 2607)
    cfg = dict(config(), schema=schema)
    path = tmp_path / "old-config.json"
    ocr.write(path, cfg)
    with pytest.raises(ValueError, match="policy"):
        ocr.generate(path, tmp_path / "missing", "0" * 64, tmp_path / "pool")
    with pytest.raises(ValueError, match="current"):
        ocr.select_real([], cfg)
    with pytest.raises(ValueError, match="current"):
        ocr.labels(Counter(), cfg)
    assert not (tmp_path / "pool").exists()


def tail_config():
    return json.loads((ROOT / "configs/ocr-synthetic.json").read_text())


def test_joint_tail_selection_meets_all_caps_and_exact_A():
    parents = [
        dict(id=f"{p}-{i:02d}", text=p + ("A" if i % 2 else "B") + "12345")
        for p in "皖川苏京"
        for i in range(12)
    ]
    cfg = dict(tail_config(), real_province_caps={c: 3 for c in "皖川苏"}, A_target=4)
    usage = [0] * len(parents)
    previous = None
    for epoch in range(1, 11):
        selected, detail = ocr.select_real(parents, cfg, epoch, usage, previous)
        assert ocr.select_real(parents, cfg, epoch, usage, previous) == (selected, detail)
        counts = Counter("".join(parents[i]["text"] for i in selected))
        assert all(counts[c] == 3 for c in "皖川苏")
        assert counts["A"] == 4
        for i in selected:
            usage[i] += 1
        previous = selected
    impossible = [dict(p, text=p["text"][0] + "AAAAAA") for p in parents]
    with pytest.raises(ValueError, match="require more A"):
        ocr.select_real(impossible, cfg)


def test_tail_labels_exact_provinces_letter_priority_and_low_digit_fill():
    real = Counter({c: 100 for c in ocr.ORDINARY_VOCABULARY})
    real.update(A=100)
    real["京"] = real["沪"] = real["4"] = 0
    real["U"] = real["W"] = 80
    cfg = dict(tail_config(), province_floor=8, letter_floor=100, digit_targets={"4": 10})
    texts, counts = ocr.labels(real, cfg)
    assert len(texts) == 16
    assert ocr.labels(real, cfg) == (texts, counts)
    assert counts["京"] == counts["沪"] == 8
    assert counts["U"] >= 20 and counts["W"] >= 20
    assert counts["A"] == 0
    assert counts["4"] == 10
    assert all(counts[c] == 0 for c in "012356789")
    assert all(ocr.valid_text(t) for t in texts)
    items = ocr.expanded_items(texts, cfg)
    for i, (item, _) in enumerate(items):
        assert Counter(item["text"]) == Counter(texts[i % len(texts)])
        assert item["text"][0] == texts[i % len(texts)][0]


@pytest.mark.usefixtures("glyph_atlas")
def test_tail_render_and_sampler_replay(tmp_path):
    from plate_recognition.training.data.ocr_sampling import OCREpochSampler

    split = tmp_path / "split"
    split_fixture(split)
    rows = ocr.read_rows(split / "all.jsonl")
    rows[0]["plates"][0]["text"] = "京A12045"
    for name in ("all", "train", "val", "test"):
        subset = rows if name == "all" else [r for r in rows if r["split"] == name]
        (split / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in subset))
    manifest = json.loads((split / "manifest.json").read_text())
    manifest["records_sha256"] = digest(rows)
    ocr.write(split / "manifest.json", manifest)
    pinned = ocr.sha(split / "manifest.json")
    cfg = dict(
        tail_config(),
        real_province_caps={"京": 3},
        A_target=1,
        province_floor=1,
        letter_floor=1,
        digit_targets={"4": 10},
    )
    path = tmp_path / "config.json"
    ocr.write(path, cfg)
    pools = [tmp_path / "first", tmp_path / "second"]
    for pool in pools:
        ocr.generate(path, split, pinned, pool)
    assert {p.name: ocr.sha(p) for p in pools[0].iterdir() if p.is_file()} == {
        p.name: ocr.sha(p) for p in pools[1].iterdir() if p.is_file()
    }
    a = OCREpochSampler.from_pool(pools[0], ocr.sha(pools[0] / "manifest.json"))
    first = a.plan(1)
    state = a.state_dict()
    b = OCREpochSampler.from_pool(pools[0], ocr.sha(pools[0] / "manifest.json"))
    b.load_state_dict(state)
    assert a.plan(2) == b.plan(2)
    for epoch in range(3, 7):
        planned = a.plan(epoch)
        assert planned["synthetic_character_counts"] == first["synthetic_character_counts"]
        assert planned["mixed_character_counts"]["A"] == 1
        assert planned["mixed_character_counts"]["4"] == 10


def test_tail_extra_slots_only_raise_low_letters_after_digit_target():
    real = Counter({c: 1000 for c in ocr.ORDINARY_VOCABULARY})
    real["京"] = 0
    real["A"] = 7000
    real["U"] = 100
    real["4"] = 100
    cfg = dict(tail_config(), province_floor=100, letter_floor=110, digit_targets={"4": 300})
    texts, synthetic = ocr.labels(real, cfg)
    assert len(texts) == 100
    # Only the requested digit deficit is added; every extra slot goes to letters.
    assert real["U"] + synthetic["U"] > cfg["letter_floor"]
    assert real["4"] + synthetic["4"] == 300
    assert real["U"] + synthetic["U"] > 300
    assert synthetic["A"] == 0
    assert all(synthetic[c] == 0 for c in ALNUM if c not in "U4")


def test_tail_digit_target_infeasible_budget_and_already_sufficient():
    real = Counter({c: 1000 for c in ocr.ORDINARY_VOCABULARY})
    real["京"] = 0
    cfg = dict(tail_config(), province_floor=1, letter_floor=100)
    with pytest.raises(ValueError, match="cannot fit mandatory"):
        ocr.labels(real, cfg)
    # A target below the real count never removes data or adds more digits.
    cfg["digit_targets"] = {"4": 500}
    texts, added = ocr.labels(real, cfg)
    assert len(texts) == 1 and not any(added[c] for c in "0123456789")
    for invalid in ({"4": -1}, {"A": 100}, {"4": 1.5}):
        with pytest.raises(ValueError, match="Digit targets"):
            ocr.labels(real, dict(cfg, digit_targets=invalid))


@pytest.mark.usefixtures("glyph_atlas")
def test_clean_frozen_layout_randomness_without_offline_degradation():
    class FixedGrid:
        def sample(self, item, seed):
            return 160, 64, {"target_dimensions": [160, 64]}

    renderer = ocr.Renderer(tail_config()["fonts"], FixedGrid())
    item = dict(text="京B12456", rows=["京B12456"], color="blue")
    first, geometry = renderer.render(item, 1)
    replay, replay_meta = renderer.render(item, 1)
    assert first.tobytes() == replay.tobytes() and geometry == replay_meta
    variants = set()
    for seed in (1, 2, 3, 2607):
        image, metadata = renderer.render(item, seed)
        variants.add(image.tobytes())
        assert metadata["layout_randomization"] is True
        assert metadata["degradation"]["policy"] == "clean"
        assert metadata["degradation"]["brightness"] == 1.0
        assert metadata["degradation"]["blur_sigma"] == 0
    assert len(variants) > 1
