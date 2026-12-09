"""Recovery preserves the current data, source and execution identity exactly."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from plate_recognition.detection.resolution import RESIZED_PROFILE
from plate_recognition.training.detector import resume


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    checkpoint = parent / "framework/weights/recovery.pt"
    checkpoint.parent.mkdir(parents=True)
    code = tmp_path / "trainer.py"
    code.write_text("fixture")
    monkeypatch.setattr(resume, "PROJECT_ROOT", tmp_path)
    args = SimpleNamespace(
        resume=checkpoint,
        precision="fp32",
        architecture="yolo11s-pose-p2",
        effective_batch_size=64,
        debug_random_init=False,
        initialization=code,
    )
    config = {
        k: getattr(args, k)
        for k in ("precision", "architecture", "effective_batch_size", "debug_random_init")
    }
    config["initialization"] = str(code)
    (parent / "config.json").write_text(json.dumps(config))
    (parent / "environment.json").write_text(
        json.dumps(
            dict(
                source_hashes={"trainer.py": hashlib.sha256(code.read_bytes()).hexdigest()},
                native_fingerprint="unchanged",
            )
        )
    )
    torch.save(
        dict(native_input_profile=RESIZED_PROFILE, native_fingerprint="unchanged"), checkpoint
    )
    plan = dict(checkpoint=checkpoint, data={"split": "fixed"}, completed_epochs=1)
    monkeypatch.setattr(resume, "validate_resume", lambda value: plan)
    return args, plan, code


def test_resume_rejects_changed_recipe_data_and_sources(recovery):
    args, plan, code = recovery
    assert resume.validate_batched_resume(args, plan["data"], "unchanged") == plan
    with pytest.raises(ValueError, match="recipe/source/batch"):
        resume.validate_batched_resume(args, plan["data"], "changed")
    with pytest.raises(ValueError, match="data/sampling"):
        resume.validate_batched_resume(args, {"split": "other"}, "unchanged")
    code.write_text("edited")
    with pytest.raises(ValueError, match="source changed"):
        resume.validate_batched_resume(args, plan["data"], "unchanged")
