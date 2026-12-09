"""Verify or explicitly download pinned public OCR glyphs outside the source package."""

import argparse
import hashlib
import importlib.util
import json
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("glyph_paths", ROOT / "src/paths.py")
paths = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paths)


def provision(manifest, destination, download=False, fetch=urllib.request.urlopen):
    content = Path(manifest).read_bytes()
    policy = json.loads((ROOT / "configs/ocr-synthetic.json").read_text())
    if hashlib.sha256(content).hexdigest() != policy["fonts"]["selected_atlas"]["sha256"]:
        raise ValueError("Glyph manifest identity changed")
    index = json.loads(content)
    destination = Path(destination).resolve()
    base = index["repository"].replace("https://github.com/", "https://raw.githubusercontent.com/")
    base += "/" + index["git_tree_sha1"] + "/"
    entries = [(r["path"], r["sha256"]) for r in index["files"]]
    entries.append(("atlas-index.json", hashlib.sha256(content).hexdigest()))
    missing = []
    for relative, expected in entries:
        target = (destination / relative).resolve()
        if not target.is_relative_to(destination):
            raise ValueError("Glyph path escapes configured destination")
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError("Existing glyph SHA256 mismatch: " + relative)
        else:
            missing.append((relative, expected, target))
    if missing and not download:
        raise FileNotFoundError("Missing glyph assets; use --download: " + missing[0][0])
    # Stage and verify everything before publishing any new asset; never overwrite.
    if missing:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".glyph-download-", dir=destination.parent) as temp:
            staged = []
            for relative, expected, target in missing:
                if relative == "atlas-index.json":
                    payload = content
                else:
                    from urllib.parse import quote

                    with fetch(base + quote(relative)) as stream:
                        payload = stream.read()
                if hashlib.sha256(payload).hexdigest() != expected:
                    raise ValueError("Downloaded glyph SHA256 mismatch: " + relative)
                local = Path(temp) / relative
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(payload)
                staged.append((local, target))
            for local, target in staged:
                target.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive create prevents replacing an asset installed concurrently.
                with target.open("xb") as output:
                    output.write(local.read_bytes())
    return dict(files=len(entries), downloaded=len(missing), destination=str(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.paths:
        paths.select_configuration(args.paths)
    print(
        json.dumps(
            provision(
                ROOT / "configs/glyph-atlas.json", paths.location("glyph_atlas"), args.download
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
