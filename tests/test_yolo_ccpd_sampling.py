"""Source quotas, balanced rotation, completed-epoch replay and native shape batches."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from plate_recognition.training.detector import runner
from plate_recognition.training.detector.native.data import EpochSampler
from plate_recognition.training.detector.policy import ShapeBatches

ROOT = Path(__file__).resolve().parents[1]
POLICY = dict(mode="ccpd_subset_rotation", ccpd_subset_cap=3)


class Dataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)


def scene(family, subset, index, split="train"):
    return dict(
        id=f"{family}/{subset}/{index}.jpg",
        source_id=family,
        split=split,
        width=101,
        height=65,
        sha256=f"{family}-{subset}-{index}",
        objects=[] if subset == "ccpd_np" else [dict(color="blue", layout="single")],
    )


def fixture():
    return Dataset(
        [scene("ccpd", "ccpd_base", i) for i in range(11)]
        + [scene("ccpd", "ccpd_blur", i) for i in range(7)]
        + [scene("ccpd", "ccpd_np", i) for i in range(2)]
        + [scene("ccpd-green", "train", i) for i in range(5)]
        + [scene("crpd", "images", i) for i in range(6)]
    )


def test_rotation_keeps_small_pools_and_other_families_and_balances_usage():
    data = fixture()
    sampler = EpochSampler(data, 2607, POLICY)
    usage = Counter()
    full = set(range(18, len(data)))
    for epoch in range(23):
        sampler.epoch = epoch
        indices = sampler.indices()
        assert len(indices) == len(sampler) == 19
        assert len(set(indices)) == 19 and full <= set(indices)
        assert indices == sampler.indices()
        assert sum(i < 11 for i in indices) == 3
        assert sum(11 <= i < 18 for i in indices) == 3
        usage.update(indices)
        for pool in (range(11), range(11, 18)):
            assert max(usage[i] for i in pool) - min(usage[i] for i in pool) <= 1
        replay = EpochSampler(data, 2607, POLICY)
        replay.epoch = epoch
        assert replay.indices() == indices
    sampler.epoch = 0
    first = set(sampler.indices())
    sampler.epoch = 1
    assert first != set(sampler.indices())
    assert sampler.summary()["subsets"]["crpd"]["all_retained"]
    assert data.rows == fixture().rows  # Targets and source membership are never rewritten.


@pytest.mark.parametrize("cap", [0, -1, True, 1.5])
def test_bad_caps_rejected(cap):
    with pytest.raises(ValueError, match="positive integer"):
        EpochSampler(fixture(), 2607, {**POLICY, "ccpd_subset_cap": cap})


def test_bad_policy_and_nontrain_or_unknown_sources_rejected():
    with pytest.raises(ValueError, match="only"):
        EpochSampler(fixture(), 2607, {**POLICY, "sample_weights": {}})
    for row, message in (
        (scene("ccpd", "ccpd_base", 0, split="val"), "TRAIN"),
        (scene("ccpd", "unknown", 0), "original subset"),
        (scene("other", "images", 0), "source families"),
    ):
        with pytest.raises(ValueError, match=message):
            EpochSampler(Dataset([row]), 2607, POLICY)


def test_shape_batches_preserve_the_sampled_set_and_validation_stays_complete():
    data = fixture()
    sampled = EpochSampler(data, 2607, POLICY)
    batches = ShapeBatches(sampled, data, dict(effective_batch=8, batches={"101x65": 2}))
    for epoch in range(3):
        sampled.epoch = epoch
        flat = [i for batch in batches for i in batch]
        assert Counter(flat) == Counter(sampled.indices())
        assert all(len(batch) <= 2 for batch in batches)
    validation = Dataset([{**row, "split": "val"} for row in data.rows])
    assert set(EpochSampler(validation, 2607).indices()) == set(range(len(data)))


def test_final_release_uses_default_policy_but_explicit_policy_can_override(tmp_path, monkeypatch):
    class PreparedDataset(Dataset):
        def __init__(self, selected, split, limit):
            super().__init__([{**r, "split": split} for r in fixture().rows])

    monkeypatch.setattr(runner, "NativeDataset", PreparedDataset)
    monkeypatch.setattr(
        runner, "audit_release", lambda *_: dict(version="final-native-detector-release-1")
    )
    args = SimpleNamespace(
        selected="unused",
        mechanics_fixture=False,
        train_limit=None,
        val_limit=None,
        sampling=None,
        seed=2607,
    )
    _, sampling, provenance = runner.prepare(args)
    assert sampling == json.loads((ROOT / "configs/yolo-sampling.json").read_text())
    assert sampling["ccpd_subset_cap"] == 5000
    assert provenance["sampling"] == sampling
    explicit = tmp_path / "sampling.json"
    explicit.write_text(json.dumps(POLICY))
    args.sampling = explicit
    _, sampling, provenance = runner.prepare(args)
    assert sampling == POLICY and provenance["sampling_summary"]["scenes_per_epoch"] == 19
    explicit.write_text("{}")
    _, sampling, provenance = runner.prepare(args)
    assert sampling == {} and provenance["sampling_summary"]["scenes_per_epoch"] == len(fixture())
