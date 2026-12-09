"""Orchestrate current Color/SVTR training, validation, journals and strict recovery."""

import csv
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from plate_recognition.paths import PROJECT as ROOT
from plate_recognition.paths import transform
from plate_recognition.recognition.color.model import PlateColorCNN
from plate_recognition.recognition.sequence.native import build_native
from plate_recognition.training.control import TrainingControl
from plate_recognition.training.workflow.data import OCRCollator, TaskDataset, collate_color
from plate_recognition.training.workflow.jobs import validate_job
from plate_recognition.training.workflow.sampling import make_batches

from .batching import PROFILE, padding_stats
from .data import sha
from .epoch import EpochTrainer
from .evaluation import classification_metrics, evaluate, validation_loader
from .loading import close_loader, configured_collator, loader_options
from .state import Progress, append, finish, restore, restore_rng, save_epoch, sources, write_json


def training_batches(job, dataset):
    if job["task"] == "plate_color" and (
        job.get("data_kind") != "real"
        or any(job.get(k) for k in ("train_limit", "parent_draws", "fixed_pool_sampling"))
    ):
        raise ValueError("Color requires complete real TRAIN pools and yellow-based quotas")
    return make_batches(dataset, job)


def configuration(job, dataset, validation, device, control):
    return transform(
        dict(
            job={k: v for k, v in job.items() if k != "output"},
            data=dataset.fingerprint,
            vocabulary=dataset.vocabulary,
            color_classes=dataset.classes if job["task"] == "plate_color" else None,
            source_sha256=sources(),
            torch=torch.__version__,
            lock_sha256={p: sha(ROOT / p) for p in ("uv.lock", "environments/cuda128/uv.lock")},
            native_resolution=True,
            batching_profile=PROFILE,
            validation=validation.fingerprint,
            validation_origin="real",
            checkpoint_selection="best_validation_" + control.checkpoint_settings["monitor"],
            gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
            metric_definitions={
                "train": "Online pre-update predictions on consumed augmented TRAIN",
                "validation": "Epoch-end model on complete unaugmented real VAL; every epoch",
                "loss": "Mean cross entropy (Color) or mean label-length-normalized CTC (OCR)",
                "exact": "Correct complete crop transcriptions (OCR) or classes (Color) / examples",
                "cer": "Total edits / reference characters; may exceed 1; null for Color",
                "balanced_accuracy": "Mean recall over classes with reference support",
                "macro_f1": "Mean F1 over supported reference classes; undefined precision is 0",
                "lr": "Learning rate used this epoch; lr_next is after epoch-end scheduler",
                "checkpoints": "best.pt: VAL-selected; last.pt/recovery.pt: latest full epoch",
            },
        )
    )


def record_epoch(output, record, confusion, classes, validation, control, optimizer, elapsed):
    loss, exact, cer, metrics = validation
    epoch, step = record["epoch"], record["global_step"]
    append(
        output / "validation-breakdown.jsonl",
        dict(run=output.name, epoch=epoch, global_step=step, **metrics),
    )
    decision = control.step({**metrics, "cer": cer, "row_exact": exact}, epoch, optimizer)
    append(output / "training-control.jsonl", decision)
    record.update(
        validation_examples=metrics["examples"],
        validation_correct=metrics["correct"],
        validation_edit_errors=metrics["edit_errors"],
        validation_characters=metrics["characters"],
        validation_loss=loss,
        validation_exact=exact,
        validation_cer=cer,
        elapsed_seconds=elapsed,
        balanced_val_loss=metrics.get("balanced_val_loss"),
        control_monitor=control.settings["monitor"],
        control_value=decision["value"],
        es_bad=control.es_bad,
        lr_bad=control.lr_bad,
        lr_cooldown=control.cooldown,
        lr_next=optimizer.param_groups[0]["lr"],
        lr_reduced=decision["lr_reduced"],
        stop_reason=control.stop_reason,
    )
    if classes:
        train = classification_metrics(confusion, classes)
        append(
            output / "training-breakdown.jsonl",
            dict(run=output.name, epoch=epoch, global_step=step, **train),
        )
        record.update(
            train_accuracy=record["train_exact"],
            validation_accuracy=exact,
            train_balanced_accuracy=train["balanced_accuracy"],
            balanced_accuracy=metrics["balanced_accuracy"],
            train_macro_f1=train["macro_f1"],
            macro_f1=metrics["macro_f1"],
        )
    append(output / "epochs.jsonl", record)
    with (output / "epochs.csv").open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(record)
        stream.flush()
    return decision


def run_job(job, *, resume=None, parent_sha256=None, stop_after_epoch=0):
    validate_job(job)
    if type(stop_after_epoch) is not int or not 0 <= stop_after_epoch <= job["epochs"]:
        raise ValueError("Stop epoch must be a nonnegative boundary within the training budget")
    torch.set_num_threads(job["threads"])
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    torch.manual_seed(job["seed"])
    device = torch.device(job["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; no implicit CPU fallback")
    dataset, validation = (TaskDataset(job, split) for split in ("train", "validation"))
    batches = training_batches(job, dataset)
    classification = job["task"] == "plate_color"
    model = (
        PlateColorCNN(classes=dataset.classes)
        if classification
        else build_native("svtr", len(dataset.vocabulary) + 1)
    )
    model = model.to(device)
    if job.get("gradient_checkpointing") and hasattr(model, "stages"):
        model.gradient_checkpointing = True
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=job["lr"], weight_decay=job["weight_decay"]
    )
    criterion = (
        torch.nn.CrossEntropyLoss()
        if classification
        else torch.nn.CTCLoss(zero_infinity=False, reduction="none")
    )
    collator = configured_collator(
        collate_color if classification else OCRCollator(dataset.vocabulary), job
    )
    loader = DataLoader(dataset, batch_sampler=batches, collate_fn=collator, **loader_options(job))
    val_loader = validation_loader(validation, collator, job)
    control = TrainingControl(job["training_control"])
    if job["epochs"] != control.settings["max_epochs"]:
        raise ValueError("Training requires full real validation and the configured epoch budget")
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=False)
    config = configuration(job, dataset, validation, device, control)
    progress = Progress()
    completed_epoch = 0
    try:
        if resume:
            progress = restore(
                resume,
                parent_sha256,
                output=output,
                config=config,
                model=model,
                optimizer=optimizer,
                batches=batches,
                control=control,
                stop_after_epoch=stop_after_epoch,
            )
        write_json(output / "config.json", config)
        for relative, digest in config["source_sha256"].items():
            target = output / "source-snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
            if sha(target) != digest:
                raise ValueError("Source changed at job initialization")
        started = time.monotonic()

        def elapsed():
            return progress.elapsed_offset + time.monotonic() - started

        write_json(output / "status.json", dict(state="running", pid=os.getpid()))
        if progress.rng:
            restore_rng(progress.rng)
        trainer = EpochTrainer(
            job, dataset, loader, model, optimizer, criterion, device, output, elapsed, progress
        )
        for epoch in range(progress.start, job["epochs"] + 1):
            model.train()
            batches.epoch = epoch
            append(
                output / "batching.jsonl",
                {
                    "run": output.name,
                    "epoch": epoch,
                    **padding_stats(list(batches), dataset.rows, job["task"]),
                    **batches.audit(),
                    "configured_batch": job["batch_size"],
                    "accumulation": job["accumulation"],
                    "effective_batch": job["batch_size"] * job["accumulation"],
                },
            )
            record, confusion = trainer.run(epoch)
            measured = evaluate(model, validation, collator, job, device, loader=val_loader)
            decision = record_epoch(
                output,
                record,
                confusion,
                dataset.classes if classification else [],
                measured,
                control,
                optimizer,
                elapsed(),
            )
            save_epoch(
                output, config, model, optimizer, batches, control, progress, record, decision
            )
            completed_epoch = epoch
            print(json.dumps(record), flush=True)
            if stop_after_epoch and epoch >= stop_after_epoch and not control.stopped:
                write_json(
                    output / "status.json",
                    dict(state="stopped_at_epoch_boundary", completed_epoch=epoch),
                )
                return
            if control.stopped:
                break
        finish(output, model, control, progress, completed_epoch, job["epochs"])
    except BaseException as error:
        write_json(
            output / "status.json",
            dict(
                state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=repr(error),
                global_step=progress.step,
            ),
        )
        raise
    finally:
        close_loader(loader)
        close_loader(val_loader)
