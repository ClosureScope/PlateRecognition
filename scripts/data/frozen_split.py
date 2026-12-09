"""The shared local/Modal entry point for the immutable, accepted v8 split."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_SHA256 = "64e5fb0f66c05a23bbf400baae3a9e4cd9e1c9a62309f83eb8d95108db2a553f"


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def module(name, project=ROOT):
    spec = importlib.util.spec_from_file_location(name, project / f"src/training/data/{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def digest_rows(rows):
    h = hashlib.sha256(b"[")
    for i, row in enumerate(rows):
        if i:
            h.update(b",")
        h.update(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        )
    h.update(b"]")
    return h.hexdigest()


def check_contract(project=ROOT, runtime=True):
    contract = json.loads((project / "configs/frozen-split-v8.json").read_text())
    if contract["reference_sha256"] != REFERENCE_SHA256:
        raise ValueError("Frozen reference identity changed; create a new reviewed version")
    path = project / contract["reference"]
    if file_sha(path) != REFERENCE_SHA256:
        raise ValueError("Frozen reference bytes changed")
    expected = json.loads(path.read_text())
    for name, sha in expected["implementation_sha256"].items():
        if file_sha(project / name) != sha:
            raise ValueError("Frozen split implementation changed: " + name)
    for name, sha in contract["lock_sha256"].items():
        if file_sha(project / name) != sha:
            raise ValueError("Frozen dependency lock changed: " + name)
    for name, sha in contract.get("support_implementation_sha256", {}).items():
        if file_sha(project / name) != sha:
            raise ValueError("Frozen staging/verification implementation changed: " + name)
    if runtime:
        if sys.version_info[:2] != (3, 12):
            raise ValueError("Frozen split requires Python 3.12")
        if (
            module("raw_scope", project).quality_module().environment()
            != expected["near_duplicate_environment"]
        ):
            raise ValueError("Frozen split image-processing software/method differs")
    return contract, expected


def verify_products(filter_dir, split_dir, expected, project=ROOT):
    """Check actual bytes, not just counts or hashes copied from a summary."""
    split = module("split_raw", project)
    summary = json.loads((filter_dir / "summary.json").read_text())
    if summary["policy"] != expected["filter_policy"] or summary["deletion_requested"]:
        raise ValueError("Unexpected filter policy or destructive filtering")
    if summary["counts"] != expected["input_counts"]:
        raise ValueError("Frozen source/kept/excluded counts differ")
    actual = {}
    for name, key in (("inventory", "inventory_sha256"), ("kept", "kept_sha256")):
        actual[key] = digest_rows(split.iter_rows(filter_dir / f"{name}.jsonl"))
        if actual[key] != expected[key] or summary[key] != expected[key]:
            raise ValueError("Frozen content differs: " + name)
    wanted_excluded = digest_rows(
        r for r in split.iter_rows(filter_dir / "inventory.jsonl") if r["exclude_reasons"]
    )
    if digest_rows(split.iter_rows(filter_dir / "excluded.jsonl")) != wanted_excluded:
        raise ValueError("Excluded audit rows differ from frozen inventory decisions")
    actual["split_manifest_sha256"] = file_sha(split_dir / "manifest.json")
    if actual["split_manifest_sha256"] != expected["split_manifest_sha256"]:
        raise ValueError("Frozen split manifest differs")
    actual["split_files_sha256"] = {
        name: file_sha(split_dir / name) for name in expected["split_files_sha256"]
    }
    if actual["split_files_sha256"] != expected["split_files_sha256"]:
        raise ValueError("Frozen all/TRAIN/VAL/TEST file bytes differ")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    for family, suffix in (
        ("ccpd", "ccpd/CCPD2019"),
        ("ccpd-green", "ccpd-green/CCPD2020/ccpd_green"),
        ("crpd", "crpd"),
    ):
        parser.add_argument("--" + family, type=Path, default=ROOT / "data/raw/originals" / suffix)
    parser.add_argument("--filter-dir", type=Path, default=ROOT / "data/audits/raw-single-final-v8")
    parser.add_argument("--split-dir", type=Path, default=ROOT / "data/splits/final-v8")
    parser.add_argument(
        "--reference-output", type=Path, default=ROOT / "docs/final-raw-reproduced-v8.json"
    )
    parser.add_argument(
        "--verification-output", type=Path, default=ROOT / "docs/frozen-split-v8-local.json"
    )
    args = parser.parse_args()
    contract, expected = check_contract()
    if args.check_only:
        print(json.dumps(dict(state="frozen_contract_verified", reference_sha256=REFERENCE_SHA256)))
        return
    frozen = (ROOT / contract["reference"]).resolve()
    if args.reference_output.resolve() == frozen or args.verification_output.resolve() == frozen:
        raise ValueError("Never overwrite the frozen reference")
    if not args.verify_only:
        command = [
            sys.executable,
            "-u",
            str(ROOT / "scripts/data/prepare_raw_release.py"),
            "--expected-reference",
            str(frozen),
            "--filter-dir",
            str(args.filter_dir),
            "--split-dir",
            str(args.split_dir),
            "--reference-output",
            str(args.reference_output),
        ]
        for family in ("ccpd", "ccpd-green", "crpd"):
            path = getattr(args, family.replace("-", "_"))
            if not path.is_dir():
                raise ValueError(f"Missing independent raw source: {family}: {path}")
            command.extend(["--" + family, str(path)])
        subprocess.run(command, cwd=ROOT, check=True)
    actual = verify_products(args.filter_dir, args.split_dir, expected)
    report = dict(
        schema="frozen-split-v8-verification-1",
        state="identical_to_frozen_local_v8",
        timestamp_utc=datetime.now(UTC).isoformat(),
        independently_rebuilt=not args.verify_only,
        reference_sha256=REFERENCE_SHA256,
        implementation_sha256=expected["implementation_sha256"],
        wrapper_sha256=file_sha(Path(__file__)),
        environment=expected["near_duplicate_environment"],
        counts=expected["input_counts"],
        split_images={s: v["images"] for s, v in expected["statistics"]["by_split"].items()},
        checks=actual,
        training_started=False,
        source_files_deleted=False,
    )
    args.verification_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.verification_output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(args.verification_output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
