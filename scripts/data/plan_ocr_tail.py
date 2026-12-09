"""Plan reproducible joint OCR downsampling and tail synthesis without rendering pixels."""

import argparse
import csv
import io
import json
import platform
import tempfile
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np

from plate_recognition.paths import resolve, split_directory
from plate_recognition.training.data import ocr_synthetic as ocr
from plate_recognition.training.data.ocr_planning import LETTERS, POLICY
from plate_recognition.training.data.split_raw import (
    ALGORITHM,
    FILTER_POLICY,
    digest,
    iter_rows,
)


def plan(config_path, split_dir, expected_sha, output):
    config = json.loads(config_path.read_text())
    if config["schema"] != POLICY:
        raise ValueError("Expected joint tail v4 configuration")
    manifest_path = split_dir / "manifest.json"
    if ocr.sha(manifest_path) != expected_sha:
        raise ValueError("Split manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["algorithm"] != ALGORITHM
        or manifest["filter_policy"] != FILTER_POLICY
        or manifest["manual_exclusions_used"] is not False
        or digest(iter_rows(split_dir / "all.jsonl")) != manifest["records_sha256"]
    ):
        raise ValueError("Split metadata identity mismatch")
    train = (r for r in iter_rows(split_dir / "all.jsonl") if r["split"] == "train")
    parents = []
    for row, expected in zip_longest(iter_rows(split_dir / "train.jsonl"), train):
        if row != expected:
            raise ValueError("TRAIN membership differs from authenticated all.jsonl")
        for index, plate in enumerate(row["plates"]):
            text = plate["text"]
            style = f"{plate['color']}:{plate['layout']}"
            if not ocr.valid_text(text) or style not in ocr.STYLES:
                raise ValueError("Unexpected TRAIN label/style")
            parents.append(dict(id=f"{row['id']}:plate-{index:03d}", text=text, style=style))
    parents.sort(key=lambda p: p["id"])
    chosen, selection = ocr.select_real(parents, config)
    real = Counter("".join(parents[i]["text"] for i in chosen))
    texts, synthetic = ocr.labels(real, config)
    items = ocr.expanded_items(texts, config)
    vocabulary = ocr.ORDINARY_VOCABULARY
    mixed = real + synthetic
    # Every candidate must preserve its own family's character multiset.
    for index, (item, _) in enumerate(items):
        if Counter(item["text"]) != Counter(texts[index % len(texts)]):
            raise ValueError("Fivefold candidate changed family character frequency")
    result = dict(
        schema="ocr-tail-plan-v4",
        policy=POLICY,
        seed=config["seed"],
        reference_epoch=1,
        original_real_parents=len(parents),
        selected_real_parents=len(chosen),
        synthetic_epoch_parents=len(texts),
        synthetic_full_pool_parents=len(items),
        mixed_epoch_parents=len(chosen) + len(texts),
        real_character_occurrences=sum(real.values()),
        synthetic_character_occurrences=sum(synthetic.values()),
        mixed_character_occurrences=sum(mixed.values()),
        real_colors=dict(Counter(parents[i]["style"] for i in chosen)),
        synthetic_colors=dict(Counter(i["color"] for i, _ in items[: len(texts)])),
        selection=selection,
        frequencies={
            c: dict(real=real[c], synthetic=synthetic[c], mixed=mixed[c]) for c in vocabulary
        },
        identities=dict(
            split_manifest_sha256=expected_sha,
            train_sha256=ocr.sha(split_dir / "train.jsonl"),
            config_sha256=ocr.sha(config_path),
            sources=ocr.source_hashes(),
            planning_script_sha256=ocr.sha(Path(__file__)),
            locks={p: ocr.sha(ocr.ROOT / p) for p in ("uv.lock", "environments/cuda128/uv.lock")},
        ),
        software=dict(python=platform.python_version(), numpy=np.__version__),
        note="Reference epoch only; real redraws vary. Fivefold families preserve counts.",
        images_rendered=False,
        training_started=False,
    )
    output.mkdir(parents=True, exist_ok=False)
    ocr.write(output / "config.json", config)
    ocr.write(output / "real-selection.json", [parents[i] for i in chosen])
    with (output / "synthetic-labels.jsonl").open("w") as stream:
        for index, text in enumerate(texts):
            stream.write(
                json.dumps(dict(id=f"tail-{index:06d}", text=text), ensure_ascii=False) + "\n"
            )
    with (output / "pool-labels.jsonl").open("w") as stream:
        for item, seed in items:
            stream.write(json.dumps(dict(item, render_seed=seed), ensure_ascii=False) + "\n")
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(["category", "character", "real", "synthetic", "mixed"])
    lines = [
        "# v8 联合下采样与尾部合成参考分布",
        "",
        f"真实 {len(chosen):,} 张；每轮合成 {len(texts):,} 张；"
        f"混合 {len(chosen) + len(texts):,} 张。",
        "seed=2607，第一轮参考。仅标签规划，尚未渲染图片或训练。",
        "省份恰好补足1000；仅补数字4到10000，其余槽位优先补最低频字母；不合成A。",
        "五倍候选每族保留字符计数，因此单轮五选一不改变合成字符频率。",
        "后续真实轮换可能改变字母频率，本表不代表所有轮次。",
        "",
    ]
    categories = [
        ("省份", ocr.PROVINCES),
        ("字母", LETTERS),
        ("数字", "0123456789"),
    ]
    for category, chars in categories:
        lines += [f"## {category}", "", "| 字符 | 真实 | 合成 | 混合 |", "|---|---:|---:|---:|"]
        for c in sorted(chars, key=lambda c: (-mixed[c], c)):
            writer.writerow([category, c, real[c], synthetic[c], mixed[c]])
            lines.append(f"| {c} | {real[c]:,} | {synthetic[c]:,} | {mixed[c]:,} |")
        lines.append("")
    (output / "distribution.csv").write_text(table.getvalue())
    (output / "distribution.md").write_text("\n".join(lines) + "\n")
    result["files_sha256"] = {p.name: ocr.sha(p) for p in sorted(output.iterdir())}
    ocr.write(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=resolve, default=ocr.ROOT / "configs/ocr-synthetic.json")
    parser.add_argument("--split-dir", type=resolve, default=split_directory())
    parser.add_argument("--split-manifest-sha256", required=True)
    parser.add_argument("--output", type=resolve, required=True)
    parser.add_argument(
        "--verify", action="store_true", help="Independently replay and compare all bytes"
    )
    args = parser.parse_args()
    if args.verify:
        with tempfile.TemporaryDirectory(prefix="ocr-tail-replay-") as temporary:
            target = Path(temporary) / "plan"
            result = plan(args.config, args.split_dir, args.split_manifest_sha256, target)
            if {p.name for p in target.iterdir()} != {p.name for p in args.output.iterdir()}:
                raise ValueError("Plan file membership changed")
            for path in target.iterdir():
                if ocr.sha(path) != ocr.sha(args.output / path.name):
                    raise ValueError(f"Reproduction differs: {path.name}")
            print("Independent replay: all files byte-identical")
    else:
        result = plan(args.config, args.split_dir, args.split_manifest_sha256, args.output)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("frequencies", "identities", "files_sha256")
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
