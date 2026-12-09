"""Independently regenerate a fresh OCR pool and compare every generated file byte for byte."""

import argparse
import json
import tempfile
from pathlib import Path

from plate_recognition.paths import location, resolve, split_directory
from plate_recognition.training.data.ocr_synthetic import ROOT, generate, sha, write


def verify(config, split_dir, expected_sha, reference):
    manifest = json.loads((reference / "manifest.json").read_text())
    members = [
        "manifest.json",
        "status.json",
        *manifest["files_sha256"],
        *manifest["images_sha256"],
    ]
    actual = {str(p.relative_to(reference)) for p in reference.rglob("*") if p.is_file()}
    if actual - {"reproduction.json"} != set(members):
        raise ValueError("Unexpected or missing files in OCR pool")
    with tempfile.TemporaryDirectory(prefix="ordinary-ocr-replay-") as scratch:
        candidate = Path(scratch) / "pool"
        generate(config, split_dir, expected_sha, candidate)
        for name in members:
            if sha(reference / name) != sha(candidate / name):
                raise ValueError(f"Independent OCR reproduction differs: {name}")
    result = dict(
        passed=True,
        compared_files=len(members),
        independently_regenerated_parents=manifest["parent_count"],
        png_files_byte_identical=True,
        records_byte_identical=True,
        manifest_byte_identical=True,
        manifest_sha256=sha(reference / "manifest.json"),
        verification_script_sha256=sha(Path(__file__)),
        training_started=False,
    )
    write(reference / "reproduction.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=resolve, default=ROOT / "configs/ocr-synthetic.json"
    )
    parser.add_argument("--split-dir", type=resolve, default=split_directory())
    parser.add_argument("--split-manifest-sha256", required=True)
    parser.add_argument("--pool", type=resolve, default=location("ocr_pool"))
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.config, args.split_dir, args.split_manifest_sha256, args.pool),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
