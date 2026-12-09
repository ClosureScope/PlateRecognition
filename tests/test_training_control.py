"""Behavioral boundary tests for independent stage control, not framework patience defaults."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from plate_recognition.training.control import TrainingControl

ROOT = Path(__file__).parents[1]


def policy():
    p = json.loads((ROOT / "tests/fixtures/controller-policy.json").read_text())
    return {**p["common"], **p["ocr"]["real"]}


def optimizer(lr=0.0001):
    return SimpleNamespace(param_groups=[dict(lr=lr), dict(lr=lr)])


def test_exact_patience_cooldown_es_independence_and_best():
    control = TrainingControl(policy())
    opt = optimizer()
    records = [control.step(v, i + 1, opt) for i, v in enumerate([0.4, 0.3998, 0.4, 0.41, 0.42])]
    assert [r["lr_reduced"] for r in records] == [False, False, True, False, False]
    assert records[2]["es_bad"] == 2 and records[2]["lr_bad"] == 0
    assert records[3]["lr_bad"] == 0 and records[3]["cooldown"] == 0
    assert records[4]["stopped"] and records[4]["stop_reason"] == "early_stopping"
    assert records[4]["best_epoch"] == 1
    assert opt.param_groups[0]["lr"] == 5e-05


def test_min_epoch_gate_absolute_delta_max_and_floor():
    settings = {**policy(), "min_epochs": 6, "max_epochs": 7, "min_delta": 0.01, "es_patience": 2}
    control = TrainingControl(settings)
    opt = optimizer(1e-06)
    for epoch in range(1, 6):
        result = control.step(0.5, epoch, opt)
        assert not result["stopped"]
    assert control.step(0.5, 6, opt)["stopped"]
    assert opt.param_groups[0]["lr"] == 1e-06
    control = TrainingControl({**settings, "mode": "max"})
    opt = optimizer()
    for epoch in range(1, 8):
        result = control.step(epoch * 0.1, epoch, opt)
    assert result["stop_reason"] == "max_epochs" and result["best_epoch"] == 7


def test_resume_preserves_independent_counters_and_lr_events():
    uninterrupted, parent = (TrainingControl(policy()), TrainingControl(policy()))
    a, b = (optimizer(), optimizer())
    values = [0.5, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4, 0.3]
    expected = [uninterrupted.step(v, i + 1, a) for i, v in enumerate(values)]
    actual = [parent.step(v, i + 1, b) for i, v in enumerate(values[:3])]
    child = TrainingControl(policy())
    child.load_state_dict(parent.state_dict())
    actual += [child.step(v, i + 4, b) for i, v in enumerate(values[3:])]
    assert actual == expected and child.state_dict() == uninterrupted.state_dict()
    changed = TrainingControl({**policy(), "lr_patience": 3})
    with pytest.raises(ValueError, match="policy changed"):
        changed.load_state_dict(parent.state_dict())
    fresh = TrainingControl(policy())
    assert fresh.best is None and fresh.es_bad == fresh.lr_bad == fresh.cooldown == 0


def test_missing_nonfinite_and_out_of_order_metrics_rejected():
    control = TrainingControl(policy())
    with pytest.raises(ValueError):
        control.step(float("nan"), 1, optimizer())
    with pytest.raises(ValueError):
        control.step(0.1, 2, optimizer())
