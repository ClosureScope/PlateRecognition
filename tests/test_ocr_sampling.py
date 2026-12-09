"""Dynamic high-frequency real membership, fixed synthesis and checkpoint replay."""

import copy
import json
from pathlib import Path

import pytest

from plate_recognition.training.data.ocr_sampling import OCREpochSampler


def fixture():
    config = json.loads((Path(__file__).parents[1] / "configs/ocr-synthetic.json").read_text())
    config.update(real_province_caps={"皖": 3, "川": 3}, A_target=0)
    parents = [dict(id=f"{p}-{i}", text=p + "B11B45") for p in "皖川京" for i in range(12)]
    rows = [
        dict(
            id=f"syn-{i}-v{v}-r{j}",
            parent_plate_id=f"syn-{i}-v{v}",
            synthetic_family_id=f"family-{i}",
            synthetic_replica=v,
            plate_text="沪B11111",
            row_count=1,
            row_index=j,
            text="沪B11111",
            color_family="yellow",
            split="train",
            synthetic=True,
        )
        for i in range(3)
        for v in range(5)
        for j in range(1)
    ]
    return parents, rows, config


def test_epochs_rotate_both_sources_with_unchanged_budgets_and_other_real():
    sampler = OCREpochSampler(*fixture())
    plans = [sampler.plan(epoch) for epoch in range(1, 11)]
    for epoch, plan in enumerate(plans, 1):
        assert plan["seed"] == 2607 + epoch - 1
        assert len(plan["real_parent_ids"]) == 18
        assert all(f"京-{i}" in plan["real_parent_ids"] for i in range(12))
        assert sum(key.startswith("皖") for key in plan["real_parent_ids"]) == 3
        assert sum(key.startswith("川") for key in plan["real_parent_ids"]) == 3
        assert len(plan["synthetic_parent_ids"]) == 3
        assert len(plan["synthetic_row_ids"]) == 3
        assert len(set(plan["synthetic_row_ids"])) == 3
        for i in range(3):
            selected = [r for r in plan["synthetic_row_ids"] if r.startswith(f"syn-{i}-")]
            assert len(selected) == 1
        if epoch > 1:
            assert plan["real_parent_ids"] != plans[epoch - 2]["real_parent_ids"]
            assert plan["selection"]["selection_changed"] is True
            assert plan["synthetic_parent_ids"] != plans[epoch - 2]["synthetic_parent_ids"]
    for start in (0, 5):
        assert (
            len({p for plan in plans[start : start + 5] for p in plan["synthetic_parent_ids"]})
            == 15
        )
    assert sampler.plan(10) == plans[-1]
    assert OCREpochSampler(*fixture()).plan(10) == plans[-1]


def test_resume_repeats_sampling_and_rejects_corrupt_state_without_mutation():
    sampler = OCREpochSampler(*fixture())
    sampler.plan(4)
    state = json.loads(json.dumps(sampler.state_dict()))
    uninterrupted = sampler.plan(5)
    resumed = OCREpochSampler(*fixture())
    resumed.load_state_dict(state)
    assert resumed.plan(5) == uninterrupted
    before = resumed.state_dict()
    bad = copy.deepcopy(state)
    bad["usage"][0] += 1
    with pytest.raises(ValueError, match="usage/selection"):
        resumed.load_state_dict(bad)
    assert resumed.state_dict() == before
    with pytest.raises(ValueError, match="rewind"):
        resumed.plan(3)
    bad = copy.deepcopy(state)
    bad["synthetic_usage"][0][0] += 1
    with pytest.raises(ValueError, match="usage/selection"):
        resumed.load_state_dict(bad)
    assert resumed.state_dict() == before


def test_no_downsampling_cannot_change_membership_but_reports_it():
    parents, rows, config = fixture()
    config["real_province_caps"] = {"皖": 12, "川": 12}
    sampler = OCREpochSampler(parents, rows, config)
    first, second = sampler.plan(1), sampler.plan(2)
    assert first["real_parent_ids"] == second["real_parent_ids"]
    assert second["selection"]["selection_changed"] is False
    assert second["selection"]["actual_A"] == 0


def test_incomplete_candidates_and_out_of_scope_rows_are_rejected():
    parents, rows, config = fixture()
    with pytest.raises(ValueError, match="exactly five"):
        OCREpochSampler(parents, rows[:-1], config)
    invalid = copy.deepcopy(rows)
    invalid[0]["text"] = "京B12345"
    with pytest.raises(ValueError, match="siblings"):
        OCREpochSampler(parents, invalid, config)
    invalid = copy.deepcopy(rows)
    invalid[0]["row_count"] = 2
    with pytest.raises(ValueError, match="single-row"):
        OCREpochSampler(parents, invalid, config)


def test_default_recipe_keeps_fivefold_pool_separate_from_epoch_budget():
    root = Path(__file__).parents[1]
    recipe = json.loads((root / "configs/training.json").read_text())
    generation = json.loads((root / recipe["ocr"]["synthetic_generation"]["config"]).read_text())
    assert generation["pool_multiplier"] == 5
    assert recipe["ocr"]["fixed_pool_sampling"]["synthetic_pool_multiplier"] == 5
    assert recipe["ocr"]["pool"] is None
    assert recipe["ocr"]["architectures"] == ["svtr"]
