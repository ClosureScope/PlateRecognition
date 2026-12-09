"""Rebuild task-specific figures from saved numerical journals, never from a model."""

import json
from pathlib import Path

import numpy as np


def records(path):
    if not path.is_file():
        return []
    result = []
    for line in path.open():
        try:
            result.append(json.loads(line))
        except ValueError:
            continue
    return result


def plot_saved(run, task, output=None):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    run = Path(run)
    output = Path(output) if output else run
    output.mkdir(parents=True, exist_ok=True)
    detection = task == "detection"
    rows = records(run / ("metrics.jsonl" if detection else "epochs.jsonl"))
    if detection:
        rows = [r for r in rows if r.get("event") == "epoch"]
    else:
        validation = {r["epoch"]: r for r in records(run / "validation.jsonl")}
        for row in rows:
            val = validation.get(row["epoch"], {})
            for source, target in (
                ("accuracy", "validation_accuracy"),
                ("balanced_val_loss", "balanced_val_loss"),
            ):
                if source in val:
                    row.setdefault(target, val[source])
    if not rows:
        raise ValueError("No completed epoch records; no curves can be produced")
    classification = task == "plate_color"
    panels = [
        ("Loss", ("train_loss", "val_loss" if detection else "validation_loss")),
        ("Learning rate", ("learning_rate",) if detection else ("lr", "lr_next")),
    ]
    if classification:
        panels += [
            ("Accuracy", ("train_accuracy", "validation_accuracy")),
            ("Balanced accuracy", ("train_balanced_accuracy", "balanced_accuracy")),
            ("Macro F1", ("train_macro_f1", "macro_f1")),
            ("Balanced validation loss", ("balanced_val_loss",)),
        ]
    elif detection:
        panels += [
            ("Native box AP (selection metric)", ("native_ap50", "native_ap50_95")),
            ("Framework box AP", ("box_ap50", "box_ap50_95")),
            ("Framework pose AP", ("pose_ap50", "pose_ap50_95")),
            (
                "Training loss components",
                ("train_box", "train_pose", "train_kobj", "train_cls", "train_dfl"),
            ),
        ]
    else:
        panels += [
            ("Row exact match", ("train_exact", "validation_exact")),
            ("Character error rate (can exceed 1)", ("train_cer", "validation_cer")),
            ("Exact match counts", ("train_correct", "validation_correct")),
            ("Sample counts", ("train_examples", "validation_examples")),
        ]
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    for axis, (title, keys) in zip(axes.flat, panels, strict=True):
        plotted = False
        for key in keys:
            values = [r.get(key) for r in rows]
            if any(v is not None for v in values):
                axis.plot(
                    [r["epoch"] for r in rows],
                    [np.nan if v is None else v for v in values],
                    label=key,
                )
                plotted = True
        if plotted:
            axis.legend(fontsize=8)
        else:
            axis.text(0.5, 0.5, "Not recorded", ha="center", transform=axis.transAxes)
        axis.set(title=title, xlabel="epoch")
        axis.grid(alpha=0.2)
    figure.suptitle("Saved measurements; training metrics use evolving models and augmented TRAIN")
    figure.tight_layout()
    figure.savefig(output / "curves.png", dpi=140)
    plt.close(figure)
    if classification:
        details = records(run / "training-breakdown.jsonl")
        validation = records(run / "validation-breakdown.jsonl") or records(
            run / "validation.jsonl"
        )
        figure, axes = plt.subplots(1, 3, figsize=(15, 4))
        for axis, key in zip(axes, ("class_precision", "class_recall", "class_f1"), strict=True):
            for split, entries in (("train", details), ("validation", validation)):
                classes = entries[0]["classes"] if entries else []
                for index, name in enumerate(classes):
                    axis.plot(
                        [r["epoch"] for r in entries],
                        [r[key][index] for r in entries],
                        label=f"{split}:{name}",
                        linestyle="--" if split == "train" else "-",
                    )
            axis.set(title=key, xlabel="epoch", ylim=(0, 1.02))
            if axis.lines:
                axis.legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(output / "class-curves.png", dpi=140)
        plt.close(figure)
    (output / "curve-data.json").write_text(
        json.dumps(
            dict(
                task=task,
                source=str(run.resolve()),
                epochs=rows,
                missing_values="not recorded; never interpolated or reconstructed",
                training_metrics="online pre-update predictions on consumed augmented TRAIN",
                validation_metrics="fixed epoch-end model on complete original real VAL",
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return output / "curves.png"
