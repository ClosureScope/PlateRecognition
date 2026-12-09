"""Check published result tables against saved JSON/CSV; never run model evaluation."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def percent(value):
    return f"{value * 100:.4f}%"


def check(root=ROOT):
    metrics = root / "docs/metrics"
    current = json.loads((metrics / "test_metrics.json").read_text())
    baselines = json.loads((metrics / "baseline_test_metrics.json").read_text())["models"]
    assets = json.loads((root / "configs/assets.json").read_text())
    document = (root / "docs/RESULTS.md").read_text()
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in document.splitlines()
        if line.startswith("|")
    ]
    expected = []
    for kind in ("bbox", "quad"):
        for key, label in (("ap50", "AP50"), ("ap50_95", "AP50:95")):
            expected.append(
                [f"YOLO {kind} {label}", percent(current["localization"]["ap"][kind][key])]
            )
    for label, value in (
        ("四边形定位Precision", current["localization"]["precision"]),
        ("四边形定位Recall", current["localization"]["recall"]),
        ("Color GT准确率", current["color"]["gt_accuracy"]),
        ("Color端到端Recall", current["color"]["e2e_color_recall"]),
        ("Color端到端Precision", current["color"]["e2e_color_precision"]),
    ):
        expected.append([label, percent(value)])
    text = current["text"]
    expected.append(
        [
            "YOLO P2 + SVTR（当前版本）",
            f"{text['correct']}/{text['targets']}",
            percent(text["e2e_exact_recall"]),
            percent(text["e2e_exact_precision"]),
            percent(text["scene_all_correct"]),
        ]
    )
    for name in ("hyperlpr3", "ppvehicle", "easypr"):
        values = baselines[name]["summary"]["metrics"]["overall"]
        expected.append(
            [
                name,
                f"{values['correct']}/{values['targets']}",
                percent(values["recall"]),
                percent(values["precision"]),
                percent(values["scene_all_correct"]),
            ]
        )
    expected.append(
        [
            "SVTR（43–113px）",
            f"{text['gt_correct']}/{text['gt_targets']}",
            percent(text["gt_exact"]),
            percent(text["gt_cer"]),
        ]
    )
    values = baselines["nvidia"]["summary"]["metrics"]["overall"]
    expected.append(
        [
            "NVIDIA LPRNet",
            f"{values['correct']}/{values['targets']}",
            percent(values["exact_match"]),
            percent(values["cer"]),
        ]
    )
    for name, label in (("yolo", "YOLO P2"), ("svtr", "NativeSVTR"), ("color", "Color")):
        with (metrics / f"{name}_epochs.csv").open(newline="", encoding="utf-8") as stream:
            epochs = [int(row["epoch"]) for row in csv.DictReader(stream)]
        if epochs != list(range(1, max(epochs) + 1)):
            raise ValueError(f"Non-contiguous saved epochs: {name}")
        selected = assets[name]["selected_epoch"]
        expected.append([label, f"1–{max(epochs)}", str(selected)])
    for row in expected:
        matches = [actual for actual in rows if actual[0] == row[0]]
        if len(matches) != 1 or matches[0][: len(row)] != row:
            raise ValueError(f"RESULTS.md row differs from saved metrics: {row[0]}")
    if current["version"] not in document:
        raise ValueError("RESULTS.md does not identify the current TEST version")
    if f"{current['scenes']:,}" not in document or f"{text['targets']:,}" not in document:
        raise ValueError("RESULTS.md cohort counts differ from saved metrics")
    return len(expected)


if __name__ == "__main__":
    print(f"RESULTS.md: {check()} rows match the saved JSON/CSV and selected epochs.")
