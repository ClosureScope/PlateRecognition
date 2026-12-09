"""Regrouped epoch lengths must not suppress sample-boundary AdamW updates."""

import json
from types import SimpleNamespace

import pytest
import torch

from plate_recognition.training.detector import trainer as module


@pytest.mark.parametrize("resume", [False, True])
def test_optimizer_updates_when_framework_step_goes_backwards(tmp_path, monkeypatch, resume):
    class Base:
        def preprocess_batch(self, batch):
            return batch

        def optimizer_step(self):
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.ema.updates += 1

    monkeypatch.setattr(module, "original_factory", lambda *a: (Base, None))
    trainer, _ = module.trainer_factory(tmp_path, {}, None, "fixture", {}, {"effective_batch": 64})
    active = trainer()
    active.device = torch.device("cpu")
    active.train_loader = SimpleNamespace(native_sampler=list(range(76)))
    active.ema = SimpleNamespace(updates=0)
    weight = torch.nn.Parameter(torch.tensor(1.0))
    active.optimizer = torch.optim.AdamW([weight], lr=0.001)
    reference = torch.nn.Parameter(weight.detach().clone())
    expected_optimizer = torch.optim.AdamW([reference], lr=0.001)
    # Upstream's exact cached-nb step formula; second epoch has extra tail batches.
    last_opt_step = -1
    for epoch, sizes in enumerate(([16] * 4 + [12], [8] * 8 + [12], [16] * 4 + [12])):
        active.epoch = epoch
        active.native_seen = active.native_pending = 0
        expected_pending = 0
        for i, size in enumerate(sizes):
            active.preprocess_batch({"img": torch.empty(size, 3, 1, 1)})
            (weight.square() * size).backward()
            (reference.square() * size).backward()
            ni = i + 5 * epoch
            if ni - last_opt_step >= active.accumulate:
                active.optimizer_step()
                last_opt_step = ni
            expected_pending += size
            if expected_pending == 64 or i == len(sizes) - 1:
                expected_optimizer.step()
                expected_optimizer.zero_grad(set_to_none=True)
                expected_pending = 0
            torch.testing.assert_close(weight, reference, rtol=0, atol=0)
        assert active.native_pending == 0
        if resume and epoch == 1:
            checkpoint = tmp_path / "recovery.pt"
            torch.save(
                dict(weight=weight.detach(), optimizer=active.optimizer.state_dict()), checkpoint
            )
            state = torch.load(checkpoint, weights_only=True)
            weight = torch.nn.Parameter(state["weight"].clone())
            active.optimizer = torch.optim.AdamW([weight], lr=0.001)
            active.optimizer.load_state_dict(state["optimizer"])
            last_opt_step = -1  # Fresh framework loop after an epoch-boundary resume.
    rows = [
        json.loads(line) for line in (tmp_path / "optimizer-steps.jsonl").read_text().splitlines()
    ]
    assert [r["samples"] for r in rows] == [64, 12] * 3
    assert [r["epoch"] for r in rows] == [1, 1, 2, 2, 3, 3]
