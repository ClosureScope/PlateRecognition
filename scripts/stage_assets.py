"""Provision only hash-pinned final weights; no implicit downloads or environment installs."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("staging_paths", ROOT / "src/paths.py")
paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paths)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument(
        "--from-directory",
        type=Path,
        help="Directory containing yolo.pt, svtr.pt, color.pt and generic/yolo11s-pose.pt",
    )
    parser.add_argument("--download-generic", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.paths:
        paths.select_configuration(args.paths)
    manifest = json.loads((ROOT / "configs/assets.json").read_text())
    missing = []
    for name, entry in manifest.items():
        target = paths.location("generic_weights" if name == "generic" else name + "_weights")
        if target.exists():
            if sha(target) != entry["sha256"]:
                raise ValueError(f"Existing asset SHA256 mismatch: {target}")
            print(name, "verified")
            continue
        if args.verify_only:
            missing.append(str(target))
            continue
        original = None
        if args.from_directory:
            original = args.from_directory / Path(entry["path"]).relative_to("models/weights")
            if not original.is_file() or sha(original) != entry["sha256"]:
                raise ValueError(f"Provided asset missing or SHA256 mismatch: {original}")
        if original is None and not (name == "generic" and args.download_generic):
            missing.append(str(target))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".partial")
        if original:
            shutil.copyfile(original, temporary)
        else:
            with urllib.request.urlopen(entry["source_url"]) as stream, temporary.open("wb") as out:
                shutil.copyfileobj(stream, out)
        if sha(temporary) != entry["sha256"]:
            temporary.unlink()
            raise ValueError(f"Copied/downloaded asset SHA256 mismatch: {name}")
        temporary.replace(target)
        print(name, "provisioned")
    if missing:
        raise SystemExit("Missing assets (see configs/assets.json):\n" + "\n".join(missing))


if __name__ == "__main__":
    main()
