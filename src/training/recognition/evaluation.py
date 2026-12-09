"""Complete native Color/SVTR validation and numerical task metrics."""

import contextlib

import numpy as np
import torch
from torch.utils.data import DataLoader

from plate_recognition.recognition.sequence.model import decode, edit_distance

from .data import PaddingBatches
from .loading import close_loader, configured_collator, loader_options, validation_iterator


def classification_metrics(confusion, classes):
    matrix = confusion.to(torch.float64)
    support, predicted = matrix.sum(1), matrix.sum(0)
    correct = matrix.diag()
    recall = correct / support.clamp_min(1)
    precision = correct / predicted.clamp_min(1)
    f1 = 2 * correct / (support + predicted).clamp_min(1)
    present = support > 0
    return dict(
        classes=list(classes),
        confusion_matrix=confusion.tolist(),
        class_precision=precision.tolist(),
        class_recall=[float(v) if n else None for v, n in zip(recall, support, strict=True)],
        class_f1=f1.tolist(),
        balanced_accuracy=float(recall[present].mean()),
        macro_f1=float(f1[present].mean()),
    )


def color_counts(targets, predictions, classes):
    """Integer counts are exact; avoid one Python/Tensor operation per sample."""
    return torch.bincount(targets * classes + predictions, minlength=classes * classes).reshape(
        classes, classes
    )


def validation_loader(dataset, collator, job):
    return DataLoader(
        dataset,
        batch_sampler=PaddingBatches(dataset, job["batch_size"], job["seed"]),
        collate_fn=configured_collator(collator, job),
        **loader_options(job, validation=True),
    )


def evaluate(model, dataset, collator, job, device, *, loader=None):
    """All eligible new validation rows, no augmentation/replacement or TEST inference."""
    owned_loader = loader is None
    loader = validation_loader(dataset, collator, job) if owned_loader else loader
    try:
        return _evaluate(model, dataset, job, device, loader)
    finally:
        if owned_loader:
            close_loader(loader)


def _evaluate(model, dataset, job, device, loader):
    model.eval()
    total, count, exact, edits, chars = 0.0, 0, 0, 0, 0
    from collections import defaultdict

    by_color = defaultdict(lambda: dict(exact=0, count=0, edits=0, characters=0))
    parents = defaultdict(dict)
    classification = job["task"] == "plate_color"
    confusion = torch.zeros(
        len(dataset.classes) if job["task"] == "plate_color" else 2,
        len(dataset.classes) if job["task"] == "plate_color" else 2,
        dtype=torch.long,
    )
    class_loss_sums = torch.zeros(len(confusion), dtype=torch.float64)
    with torch.inference_mode():
        for images, sizes, targets, target_lengths, rows in validation_iterator(loader):
            with (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else contextlib.nullcontext()
            ):
                result = model(
                    images.to(device, non_blocking=job.get("pin_memory", False)),
                    sizes.to(device, non_blocking=job.get("pin_memory", False)),
                )
            if job["task"] == "plate_color":
                per_class_sample_loss = torch.nn.functional.cross_entropy(
                    result.float(), targets.to(device), reduction="none"
                )
                loss = per_class_sample_loss.mean()
                # add.at preserves sequential float64 accumulation within each
                # class, including original sample/batch order and loss values.
                np.add.at(
                    class_loss_sums.numpy(),
                    targets.numpy(),
                    per_class_sample_loss.detach().cpu().numpy(),
                )
                predictions = result.argmax(-1).cpu()
                exact += int((predictions == targets).sum())
                confusion += color_counts(targets, predictions, len(confusion))
            else:
                log_probs, lengths = result
                loss = torch.nn.functional.ctc_loss(
                    log_probs,
                    targets.to(device),
                    lengths.cpu(),
                    target_lengths,
                    reduction="mean",
                    zero_infinity=False,
                )
                predictions = decode(log_probs, lengths, dataset.vocabulary)
                for row, prediction in zip(rows, predictions, strict=True):
                    correct = int(prediction == row["text"])
                    errors = edit_distance(row["text"], prediction)
                    characters = len(row["text"])
                    exact += correct
                    edits += errors
                    chars += characters
                    bucket = by_color[row["color_family"]]
                    bucket["count"] += 1
                    bucket["exact"] += correct
                    bucket["edits"] += errors
                    bucket["characters"] += characters
                    parents[row["parent_plate_id"]][row["row_index"]] = (prediction, row["text"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite validation loss")
            total += float(loss) * len(rows)
            count += len(rows)
    if classification:
        metrics = dict(
            **classification_metrics(confusion, dataset.classes),
            balanced_val_loss=float(
                (
                    class_loss_sums[confusion.sum(1) > 0] / confusion.sum(1)[confusion.sum(1) > 0]
                ).mean()
            ),
            class_val_loss=[
                float(class_loss_sums[i] / confusion[i].sum()) if confusion[i].sum() else None
                for i in range(len(confusion))
            ],
            selection_metric=job["training_control"]["checkpoint"]["monitor"],
        )
    else:
        metrics = dict(
            by_color=dict(by_color),
            parent_exact=sum(
                all(pred == truth for pred, truth in rows.values()) for rows in parents.values()
            )
            / len(parents),
            parent_count=len(parents),
            selection_metric="cer",
        )
    metrics.update(examples=count, correct=exact, edit_errors=edits, characters=chars)
    return total / count, exact / count, edits / chars if chars else None, metrics
