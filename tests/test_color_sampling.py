"""Real-only equal color draws, full yellow inclusion and deterministic recovery."""

import copy
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from plate_recognition.training.data.color_sampling import COLORS, ColorEpochBatches
from plate_recognition.training.recognition.data import PaddingBatches
from plate_recognition.training.recognition.runner import training_batches


def fixture(yellow=7, blue=27, green=19):
    rows = [
        dict(
            id=f"{color}-{index:03}",
            parent_plate_id=f"{color}-{index:03}",
            split="train",
            synthetic=False,
            color_family=color,
            color_index=COLORS.index(color),
            layout="single",
            crop_dimensions=[81 + index % 3, 23 + index % 5],
        )
        for color, count in [("blue", blue), ("green", green), ("yellow", yellow)]
        for index in range(count)
    ]
    return SimpleNamespace(
        task="plate_color", rows=rows, classes=list(COLORS), fingerprint={"split": "train"}
    )


def selected(sampler):
    return {
        c: {
            sampler.dataset.rows[i]["id"]
            for b in sampler
            for i in b
            if sampler.dataset.rows[i]["color_family"] == c
        }
        for c in COLORS
    }


@pytest.mark.parametrize("yellow", [3, 7])
def test_actual_train_yellow_count_sets_every_color_quota(yellow):
    data = fixture(yellow)
    original = copy.deepcopy(data.rows)
    sampler = ColorEpochBatches(data, 8, 2607)
    for epoch in range(1, 4):
        sampler.epoch = epoch
        order = [i for batch in sampler for i in batch]
        assert len(order) == len(set(order)) == 3 * yellow
        assert Counter(data.rows[i]["color_family"] for i in order) == dict.fromkeys(COLORS, yellow)
        assert selected(sampler)["yellow"] == {f"yellow-{i:03}" for i in range(yellow)}
        assert len(sampler) == (3 * yellow + 7) // 8
        assert sampler.audit()["seed"] == 2607 + epoch - 1
    assert data.rows == original  # Sampling/bucketing never changes crops or metadata.


def test_blue_green_redraw_and_yellow_membership_remains_complete():
    sampler = ColorEpochBatches(fixture(), 8, 2607)
    first = selected(sampler)
    assert first == selected(sampler)
    sampler.epoch = 2
    second = selected(sampler)
    assert first["yellow"] == second["yellow"]
    assert first["blue"] != second["blue"] and first["green"] != second["green"]
    replica = ColorEpochBatches(fixture(), 8, 2607)
    replica.epoch = 2
    assert list(replica) == list(sampler)


@pytest.mark.parametrize("split", ["val", "validation", "test"])
def test_validation_and_test_rows_cannot_enter_training(split):
    data = fixture()
    data.rows[-1]["split"] = split
    with pytest.raises(ValueError, match="TRAIN"):
        ColorEpochBatches(data, 8, 2607)
    data = fixture()
    data.fingerprint["split"] = split
    with pytest.raises(ValueError, match="TRAIN"):
        ColorEpochBatches(data, 8, 2607)


def test_no_synthetic_duplicate_parent_or_replacement_fallback():
    for key, value in [("synthetic", True), ("parent_plate_id", "blue-000")]:
        data = fixture()
        data.rows[-1][key] = value
        with pytest.raises(ValueError):
            ColorEpochBatches(data, 8, 2607)
    for data in [fixture(yellow=0), fixture(7, blue=6), fixture(7, green=6)]:
        with pytest.raises(ValueError, match="yellow TRAIN|Insufficient"):
            ColorEpochBatches(data, 8, 2607)


def test_completed_epoch_recovery_matches_next_draw_and_rejects_changed_inputs():
    sampler = ColorEpochBatches(fixture(), 8, 2607)
    sampler.epoch = 3
    state = json.loads(json.dumps(sampler.state_dict()))
    child = ColorEpochBatches(fixture(), 8, 2607)
    child.load_state_dict(state)
    assert list(child) == list(sampler)
    child.epoch = sampler.epoch = 4
    assert list(child) == list(sampler) and child.audit() == sampler.audit()
    before = child.state_dict()
    state["selected_ids_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="membership"):
        child.load_state_dict(state)
    assert child.state_dict() == before
    with pytest.raises(ValueError, match="changed"):
        ColorEpochBatches(fixture(yellow=6), 8, 2607).load_state_dict(before)


def test_real_color_runner_uses_current_recipe_policy_without_resampling_val():
    recipe = json.loads((Path(__file__).parents[1] / "configs/training.json").read_text())
    policy = recipe["classification"]["color_sampling"]
    job = dict(task="plate_color", data_kind="real", batch_size=8, seed=2607, color_sampling=policy)
    data = fixture()
    sampler = training_batches(job, data)
    assert isinstance(sampler, ColorEpochBatches)
    assert sampler.audit()["samples"] == 21
    # Evaluation uses the full PaddingBatches path, independent of Color TRAIN quotas.
    data.rows = data.rows[:8]
    data.fingerprint["split"] = "validation"

    class Validation:
        task = "plate_color"
        rows = data.rows

        def __len__(self):
            return len(self.rows)

    assert sorted(i for b in PaddingBatches(Validation(), 8, 2607) for i in b) == list(range(8))
    with pytest.raises(ValueError, match="complete real TRAIN"):
        training_batches({**job, "train_limit": 1}, fixture())
