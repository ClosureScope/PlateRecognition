"""Current training state, strict recovery and atomic numerical/checkpoint journals."""

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from plate_recognition.paths import PROJECT as ROOT

from .data import sha


def sources():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "src").rglob("*.py"))}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def append(path, record):
    with path.open("a") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(x) for x in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(x) for x in value)
    return value


def checkpoint(path, value):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(cpu_tree(value), temporary)
    temporary.replace(path)


@dataclass
class Progress:
    start: int = 1
    step: int = 0
    update: int = 0
    elapsed_offset: float = 0.0
    best_score: float = -1.0
    best_epoch: int | None = None
    best_hash: str | None = None
    rng: dict | None = None


def restore(
    parent, expected_sha, *, output, config, model, optimizer, batches, control, stop_after_epoch
):
    if not expected_sha or sha(parent) != expected_sha:
        raise ValueError("Parent checkpoint hash is required and must match")
    inputs = output / "inputs"
    inputs.mkdir()
    frozen_parent = inputs / "parent.pt"
    shutil.copyfile(parent, frozen_parent)
    if sha(frozen_parent) != expected_sha:
        raise ValueError("Parent changed while copying")
    state = torch.load(frozen_parent, map_location="cpu", weights_only=False)
    if state.get("schema") != "plate-recognition-training-1":
        raise ValueError("Expected a current Color/SVTR training checkpoint")
    previous = state["config"]
    for key in (
        "job",
        "data",
        "vocabulary",
        "color_classes",
        "source_sha256",
        "torch",
        "lock_sha256",
    ):
        if previous[key] != config[key]:
            raise ValueError("Resume mismatch: " + key)
    control.load_state_dict(state["training_control"])
    progress = Progress(
        start=state["epoch"] + 1,
        step=state["global_step"],
        update=state["optimizer_step"],
        elapsed_offset=state["elapsed_seconds"],
        best_score=state["best_score"],
        best_epoch=state["best_epoch"],
        best_hash=state["best_hash"],
        rng=state["rng"],
    )
    if progress.start > config["job"]["epochs"] or control.stopped:
        raise ValueError("Training stage already completed; use its selected checkpoint")
    if stop_after_epoch and stop_after_epoch < progress.start:
        raise ValueError("Stop epoch must be after the completed parent epoch")
    key = "color_sampling_state" if config["job"]["task"] == "plate_color" else "sampling_state"
    if state.get(key, {}).get("epoch") != state["epoch"]:
        raise ValueError("Completed-epoch sampling recovery state required")
    batches.load_state_dict(state[key])
    optimizer.load_state_dict(state["optimizer"])
    model.load_state_dict(state["model"], strict=True)
    if not progress.best_hash:
        raise ValueError("Missing best validation checkpoint identity")
    best_parent = Path(parent).parent / "best.pt"
    if not best_parent.is_file() or sha(best_parent) != progress.best_hash:
        raise ValueError("Missing or modified best validation checkpoint")
    shutil.copyfile(best_parent, output / "best.pt")
    config["parent"] = dict(
        path=str(Path(parent).resolve()), sha256=expected_sha, mode="resume", epoch=state["epoch"]
    )
    return progress


def save_epoch(output, config, model, optimizer, batches, control, progress, record, decision):
    epoch = record["epoch"]
    state = dict(
        schema="plate-recognition-training-1",
        config=config,
        epoch=epoch,
        global_step=progress.step,
        optimizer_step=progress.update,
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        rng=rng_state(),
        elapsed_seconds=record["elapsed_seconds"],
        training_control=control.state_dict(),
    )
    key = "color_sampling_state" if config["job"]["task"] == "plate_color" else "sampling_state"
    state[key] = batches.state_dict()
    if decision["checkpoint_improved"]:
        progress.best_score, progress.best_epoch = decision["checkpoint_value"], epoch
        state.update(best_score=progress.best_score, best_epoch=progress.best_epoch)
        checkpoint(output / "best.pt", state)
        progress.best_hash = sha(output / "best.pt")
    state.update(
        best_score=progress.best_score, best_epoch=progress.best_epoch, best_hash=progress.best_hash
    )
    checkpoint(output / "recovery.pt", state)
    latest = output / "last.pt.tmp"
    shutil.copyfile(output / "recovery.pt", latest)
    latest.replace(output / "last.pt")
    write_json(
        output / "status.json",
        dict(state="running", completed_epoch=epoch, global_step=progress.step),
    )


def finish(output, model, control, progress, completed_epoch, epochs):
    shutil.copyfile(output / "recovery.pt", output / "last.pt")
    chosen = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(chosen["model"], strict=True)
    write_json(
        output / "selection.json",
        dict(
            rule="best_validation_" + control.checkpoint_settings["monitor"],
            epoch=completed_epoch,
            sha256=sha(output / "last.pt"),
            quality_claim=False,
            best_validation_epoch=progress.best_epoch,
            best_validation_score=progress.best_score,
            selection_metric=control.checkpoint_settings["monitor"],
            best_sha256=progress.best_hash,
            selected_checkpoint="best.pt",
            selected_epoch=progress.best_epoch,
            selected_sha256=progress.best_hash,
            best_at_epoch_budget=progress.best_epoch == epochs,
            convergence_claim=False,
            stop_reason=control.stop_reason,
            restored_best=True,
        ),
    )
    write_json(
        output / "status.json",
        dict(
            state="completed",
            completed_epoch=completed_epoch,
            global_step=progress.step,
            last_sha256=sha(output / "last.pt"),
            best_sha256=progress.best_hash,
        ),
    )
