"""Audit the regenerated pool against the original frozen labels/budgets/frequencies."""

import argparse
import csv
import hashlib
import json

from plate_recognition.paths import location, resolve
from plate_recognition.training.data import ocr_synthetic as ocr


def audit_pool(pool, contract):
    manifest = json.loads((pool / "manifest.json").read_text())
    expected = contract["expected"]
    if manifest["state"] != "completed" or manifest["generation_augmentation"] is not False:
        raise ValueError("Expected a completed clean pool")
    for key in ("parent_count", "epoch_parent_count", "real_parent_count"):
        if manifest[key] != expected[key]:
            raise ValueError(f"Frozen pool budget changed: {key}")
    if (
        ocr.digest(json.loads((pool / "real-selection.json").read_text())["parent_ids"])
        != expected["real_parent_ids_sha256"]
    ):
        raise ValueError("Frozen real parent selection changed")
    with (pool / "character-frequency.csv").open() as stream:
        frequencies = {
            r["character"]: {k: int(r[k]) for k in ("selected_real", "synthetic", "mixed")}
            for r in csv.DictReader(stream)
        }
    for c, values in expected["frequencies"].items():
        if frequencies[c] != dict(
            selected_real=values["real"], synthetic=values["synthetic"], mixed=values["mixed"]
        ):
            raise ValueError(f"Frozen character frequency changed: {c}")
    clean = 0
    label_hash = hashlib.sha256()
    for row in ocr.iter_rows(pool / "records.jsonl"):
        meta = row["render_metadata"]
        if row["generation_augmentation"] is not False or meta["layout_randomization"] is not True:
            raise ValueError("Unexpected baseline layout or offline augmentation detected")
        if meta["degradation"]["policy"] != "clean":
            raise ValueError("Degraded fixed parent detected")
        if ocr.sha(pool / row["path"]) != row["sha256"]:
            raise ValueError("PNG differs from generated record")
        if clean < expected["epoch_parent_count"]:
            label_hash.update(
                (
                    json.dumps(dict(id=f"tail-{clean:06d}", text=row["text"]), ensure_ascii=False)
                    + "\n"
                ).encode()
            )
        clean += 1
    if label_hash.hexdigest() != expected["labels_sha256"]:
        raise ValueError("Generated labels differ from approved label plan")
    if clean != expected["parent_count"]:
        raise ValueError("Pool row count differs")
    return dict(parents=clean, layout_randomization=True, generation_augmentation=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=resolve, default=location("ocr_pool"))
    args = parser.parse_args()
    reference = json.loads((ocr.ROOT / "configs/ocr-reference.json").read_text())
    print(json.dumps(audit_pool(args.pool, reference), ensure_ascii=False, indent=2))
