"""Provision official assets only. Never reads TEST/VAL or starts inference/training."""

import argparse
import os
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "baseline_support"))
from common import ROOT, paths, read, sha, write


def matches(path, digest):
    return path.is_file() and sha(path) == digest


def verify_assets(root):
    manifest = read(ROOT / "configs/baseline-assets.json")
    errors = []
    for spec in manifest["files"]:
        expected = spec.get("required", {spec["path"]: spec["sha256"]})
        for relative, digest in expected.items():
            if not matches(root / relative, digest):
                errors.append(relative)
    for relative, identity in read(ROOT / "configs/baseline-ppvehicle-identity.json").items():
        path = root / "ppvehicle" / relative
        if not path.exists() or read(path) != identity:
            errors.append("ppvehicle/" + relative)
    if errors:
        raise RuntimeError("Missing or changed official assets: " + ", ".join(errors))
    return dict(
        state="verified",
        official_file_checks=sum(len(s.get("required", {})) or 1 for s in manifest["files"]),
    )


def prepare(root, download=False):
    manifest = read(ROOT / "configs/baseline-assets.json")
    for spec in manifest["files"]:
        expected = spec.get("required", {spec["path"]: spec["sha256"]})
        if all(matches(root / p, h) for p, h in expected.items()):
            continue
        if not download:
            continue
        # Existing linked asset stores are deliberately read-only.
        destination = root / spec["path"]
        if any(p.is_symlink() for p in [destination, *destination.parents] if p != root):
            raise RuntimeError("Refusing to modify a linked external asset: " + str(destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not matches(destination, spec["sha256"]):
            if destination.exists():
                raise RuntimeError("Existing asset identity mismatch: " + str(destination))
            temp = destination.with_suffix(destination.suffix + ".download")
            with urllib.request.urlopen(spec["url"], timeout=120) as response, temp.open("wb") as f:
                while chunk := response.read(1024 * 1024):
                    f.write(chunk)
            if sha(temp) != spec["sha256"]:
                raise RuntimeError("Download SHA256 mismatch: " + spec["url"])
            os.replace(temp, destination)
        if spec.get("archive"):
            target = root / spec["extract_to"]
            if spec["archive"] == "zip":
                with zipfile.ZipFile(destination) as stream:
                    assert all(
                        not Path(p).is_absolute() and ".." not in Path(p).parts
                        for p in stream.namelist()
                    )
                    stream.extractall(target)
            else:
                with tarfile.open(destination) as stream:
                    stream.extractall(target, filter="data")
    for relative, identity in read(ROOT / "configs/baseline-ppvehicle-identity.json").items():
        path = root / "ppvehicle" / relative
        if not path.exists():
            if (root / "ppvehicle").is_symlink():
                raise RuntimeError("Missing linked model metadata")
            write(path, identity)
    return verify_assets(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path)
    parser.add_argument("--paths", type=Path)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing pinned official sources/weights; fails on changed identity",
    )
    parser.add_argument("--build-easypr", action="store_true")
    args = parser.parse_args()
    if args.paths:
        paths.select_configuration(args.paths)
    root = (
        paths.resolve(args.assets_root) if args.assets_root else paths.location("baseline_assets")
    )
    print(prepare(root, args.download))
    if args.build_easypr:
        subprocess.run(
            [
                "cmake",
                "-S",
                str(ROOT / "scripts/evaluation/easypr"),
                "-B",
                str(root / "easypr-worker-build"),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBASELINE_ASSETS_ROOT=" + str(root),
            ],
            check=True,
        )
        subprocess.run(
            ["cmake", "--build", str(root / "easypr-worker-build"), "-j", "4"], check=True
        )
