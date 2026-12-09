"""Filter and split the three COMPLETE original local datasets; freeze the cloud reference.

All original bytes must already be restored/extracted under --raw-root. The same
script later runs against independent cloud downloads using --expected-reference.
"""

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    path = ROOT / f"src/training/data/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    raw, split = module("raw_scope"), module("split_raw")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/originals")
    for family in ("ccpd", "crpd", "ccpd-green"):
        parser.add_argument("--" + family, type=Path, help="Exact inventory-relative source root")
    parser.add_argument(
        "--ccpd-archive",
        type=Path,
        help="Complete original archive, including a retained backup outside this worktree",
    )
    parser.add_argument("--filter-dir", type=Path, default=ROOT / "data/audits/raw-single-final-v8")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "data/splits/final-v8")
    parser.add_argument(
        "--reference-output", type=Path, default=ROOT / "docs/final-raw-reference-v8.json"
    )
    parser.add_argument("--expected-reference", type=Path)
    parser.add_argument("--seed", type=int, default=2607)
    args = parser.parse_args()
    args.raw_root = args.raw_root.resolve()
    sources = {
        family: (getattr(args, family.replace("-", "_")) or args.raw_root / family).resolve()
        for family in ("ccpd", "crpd", "ccpd-green")
    }
    implementation = {
        name: raw.file_sha(ROOT / name)
        for name in (
            "scripts/data/prepare_raw_release.py",
            "src/training/data/raw_scope.py",
            "src/training/data/raw_quality.py",
            "src/training/data/split_raw.py",
        )
    }
    expected = json.loads(args.expected_reference.read_text()) if args.expected_reference else None
    near_environment = raw.quality_module().environment()
    if expected and expected.get("near_duplicate_environment") != near_environment:
        raise ValueError("Cloud near-duplicate audit requires the frozen local software/method")
    if expected is None:
        restoration_path = args.raw_root / "restoration.json"
        blue_path = args.raw_root.parent / "acquisition/ccpd2019/completed.json"
        blue_marker = args.raw_root / "ccpd/.extraction-complete.json"
        if not all(p.is_file() for p in (restoration_path, blue_path, blue_marker)):
            raise ValueError(
                "Complete original source restoration/extraction receipts are required"
            )
        restored = json.loads(restoration_path.read_text())
        blue = json.loads(blue_path.read_text())
        marker = json.loads(blue_marker.read_text())
        archive = args.ccpd_archive or args.raw_root.parent / "archives/CCPD2019.tar.xz"
        if (
            blue["archive_bytes"] != 13164924944
            or restored["crpd_images"] != 33757
            or blue["extraction"] != marker
            or not archive.is_file()
            or archive.stat().st_size != blue["archive_bytes"]
            or raw.file_sha(archive) != marker["archive_sha256"]
        ):
            raise ValueError("Original source completeness receipt mismatch")
        extracted_files = sum(p.is_file() and p != blue_marker for p in sources["ccpd"].rglob("*"))
        if extracted_files != marker["files"]:
            raise ValueError("CCPD extraction differs from complete archive receipt")
        for family, count in (("crpd", 33757), ("ccpd-green", 11776)):
            actual = sum(p.suffix.lower() in raw.IMAGE_SUFFIXES for p in sources[family].rglob("*"))
            if actual != count:
                raise ValueError(f"Incomplete original source: {family}: {actual}/{count}")
    if expected and (
        expected["implementation_sha256"] != implementation or expected["seed"] != args.seed
    ):
        raise ValueError("Cloud must use exactly the frozen local preparation scripts and seed")
    if args.filter_dir.exists():
        summary = json.loads((args.filter_dir / "summary.json").read_text())
        if summary["policy"] != raw.POLICY or summary["deletion_requested"]:
            raise ValueError("Previous filter scope is obsolete; use a fresh single-row audit")
    else:
        summary = raw.run(
            sources,
            args.filter_dir,
            delete=False,
            expected_inventory=expected["inventory_sha256"] if expected else None,
        )
    if expected and summary["inventory_sha256"] != expected["inventory_sha256"]:
        raise ValueError("Raw inventory differs from frozen local inputs")
    if args.split_dir.exists():
        manifest = json.loads((args.split_dir / "manifest.json").read_text())
        if (
            manifest["inventory_sha256"] != summary["inventory_sha256"]
            or manifest["kept_sha256"] != summary["kept_sha256"]
            or manifest["seed"] != args.seed
        ):
            raise ValueError("Existing split belongs to another inventory or seed")
    else:
        print("Filtering complete; building grouped single-row 8:1:1 splits", flush=True)
        manifest = split.build(
            args.filter_dir,
            args.split_dir,
            args.seed,
            expected_inventory=expected["inventory_sha256"] if expected else None,
        )
    print("Checking every kept original image/label hash and split membership", flush=True)
    verification = split.verify(
        args.split_dir,
        sources,
        expected_manifest=expected["split_manifest_sha256"] if expected else None,
    )
    rows = split.read_rows(args.split_dir / "all.jsonl")
    # Keep excluded originals intact; training consumes only the kept split.
    inventory = split.read_rows(args.filter_dir / "inventory.jsonl")
    if raw.digest(inventory) != summary["inventory_sha256"]:
        raise ValueError("Original audit inventory changed")
    for family, source in sources.items():
        actual = {
            p.relative_to(source).as_posix()
            for p in source.rglob("*")
            if p.suffix.lower() in raw.IMAGE_SUFFIXES
        }
        wanted = {r["path"] for r in inventory if r["dataset"] == family}
        if actual != wanted:
            raise ValueError(f"Extra/missing source images relative to frozen release: {family}")
    partial = Counter(r["split"] for r in rows if r.get("annotation_status") == "partial")
    negatives = Counter(
        r["split"] for r in rows if r.get("annotation_status") == "confirmed_negative"
    )
    reference = dict(
        schema="final-raw-local-cloud-reference-1",
        seed=args.seed,
        inventory_sha256=summary["inventory_sha256"],
        kept_sha256=summary["kept_sha256"],
        split_manifest_sha256=raw.file_sha(args.split_dir / "manifest.json"),
        split_files_sha256={
            name: raw.file_sha(args.split_dir / name)
            for name in ("all.jsonl", "train.jsonl", "val.jsonl", "test.jsonl")
        },
        implementation_sha256=implementation,
        input_counts=summary["counts"],
        by_dataset=summary["by_dataset"],
        statistics=manifest["statistics"],
        retained_partial_annotations=dict(partial),
        confirmed_negative_images=dict(negatives),
        prior_manual_exclusions_used=False,
        complete_official_source_scope=True,
        filter_policy=raw.POLICY,
        near_duplicate_environment=near_environment,
        rule=summary["rule"],
        partial_policy="Preserved with partial status; never automatically treated as negative",
        cloud_contract=(
            "Independent original downloads; identical source member paths/bytes/labels, "
            "scripts and seed; abort on mismatch"
        ),
    )
    args.reference_output.parent.mkdir(parents=True, exist_ok=True)
    args.reference_output.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + "\n")
    # This small summary marks raw splitting complete; it does not claim native
    # task crops/model training adapters are finished.
    print(
        json.dumps(
            dict(verification=verification, reference=reference), ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
