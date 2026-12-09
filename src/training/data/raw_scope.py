"""Original CCPD/CCPD-green/CRPD content and perceptual-duplicate filtering.

No old release, quality blacklist or image-based color guess is used.
Audit-only fingerprints use reduced views; original/model input pixels are unchanged.
CCPD color is supplied by the original dataset family; CRPD color is author type 3.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import re
import struct
import sys
import unicodedata
from collections import Counter
from pathlib import Path

PROVINCES = list("皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学O")
LETTERS = list("ABCDEFGHJKLMNPQRSTUVWXYZ") + ["O"]
SYMBOLS = LETTERS[:-1] + list("0123456789") + ["O"]
SPECIAL = set("警学挂")
ORDINARY_CHARACTERS = set(PROVINCES[:31]) | set(LETTERS[:-1]) | set("0123456789")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
POLICY = "raw-single-row-quality-neardup-rules-v8"


def quality_module():
    name = "raw_quality"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("raw_quality.py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def image_dimensions(path):
    """Read stored raster dimensions without decoding, EXIF rotation or resizing."""
    with Path(path).open("rb") as stream:
        header = stream.read(26)
        if header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
            width, height = struct.unpack(">II", header[16:24])
        elif header[:2] == b"BM":
            dib = struct.unpack("<I", header[14:18])[0]
            if dib == 12:
                width, height = struct.unpack("<HH", header[18:22])
            elif dib >= 40:
                width, height = struct.unpack("<ii", header[18:26])
                height = abs(height)
            else:
                raise ValueError("Unsupported BMP header")
        elif header[:2] == b"\xff\xd8":
            stream.seek(2)
            while True:
                if stream.read(1) != b"\xff":
                    raise ValueError("Invalid JPEG marker")
                marker = stream.read(1)
                while marker == b"\xff":
                    marker = stream.read(1)
                if not marker or marker in (b"\xda", b"\xd9"):
                    raise ValueError("Missing JPEG frame dimensions")
                if marker[0] in (0x01, *range(0xD0, 0xD8)):
                    continue
                length = struct.unpack(">H", stream.read(2))[0]
                if length < 2:
                    raise ValueError("Invalid JPEG segment length")
                if marker[0] in (
                    0xC0,
                    0xC1,
                    0xC2,
                    0xC3,
                    0xC5,
                    0xC6,
                    0xC7,
                    0xC9,
                    0xCA,
                    0xCB,
                    0xCD,
                    0xCE,
                    0xCF,
                ):
                    _, height, width = struct.unpack(">BHH", stream.read(5))
                    break
                stream.seek(length - 2, 1)
        else:
            raise ValueError("Unsupported or invalid image header")
    if width < 1 or height < 1:
        raise ValueError("Invalid image dimensions")
    return width, height


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    h = hashlib.sha256()
    if isinstance(value, list):
        h.update(b"[")
        for i, row in enumerate(value):
            if i:
                h.update(b",")
            h.update(encoded(row).encode("utf-8"))
        h.update(b"]")
    else:
        h.update(encoded(value).encode("utf-8"))
    return h.hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(encoded(value) + "\n", encoding="utf-8")


def normalized(text):
    return unicodedata.normalize("NFC", text).strip()


def ccpd_plate(path, green=False):
    if "ccpd_np" in {part.lower() for part in path.parts}:
        return []  # Official no-plate subset, never inferred from a malformed label.
    fields = path.stem.split("-")
    if len(fields) != 7:
        # Signed author coordinates contain the same '-' used as a field separator.
        match = re.fullmatch(
            r"([^-]+)-([^-]+)-(-?\d+&-?\d+_-?\d+&-?\d+)-"
            r"((?:-?\d+&-?\d+_){3}-?\d+&-?\d+)-([^-]+)-([^-]+)-([^-]+)",
            path.stem,
        )
        if match is None:
            raise ValueError("Expected seven original CCPD filename fields")
        fields = match.groups()
    indices = [int(v) for v in fields[4].split("_")]
    if len(indices) != (8 if green else 7) or any(v < 0 for v in indices):
        raise ValueError("Unexpected CCPD text length/index")
    chars = [PROVINCES[indices[0]], LETTERS[indices[1]]]
    chars.extend(SYMBOLS[i] for i in indices[2:])
    raw = [[int(v) for v in p.split("&")] for p in fields[3].split("_")]
    if len(raw) != 4 or any(len(p) != 2 for p in raw):
        raise ValueError("Invalid original CCPD corners")
    return [
        dict(
            text="".join(chars),
            text_known="O" not in chars,
            color="green" if green else "blue",
            layout="single",
            quad=[raw[i] for i in (2, 3, 0, 1)],
            annotation_basis="CCPD original filename; color from source family",
        )
    ]


def crpd_plates(path):
    plates = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        parts = line.replace(",", " ").split(maxsplit=9)
        if len(parts) not in (9, 10):
            raise ValueError("Expected original CRPD: eight coordinates, type, optional text")
        coords = [float(v) for v in parts[:8]]
        kind = int(parts[8])
        if kind not in (0, 1, 2, 3) or not all(math.isfinite(v) for v in coords):
            raise ValueError("Invalid CRPD type/corners")
        plates.append(
            dict(
                text=normalized(parts[9]) if len(parts) == 10 else "",
                text_known=len(parts) == 10 and bool(parts[9].strip()),
                author_type=kind,
                color={0: "blue", 1: "yellow", 2: "yellow", 3: "white"}[kind],
                layout={0: "single", 1: "single", 2: "double_2_5", 3: "unknown"}[kind],
                raw_quad=[coords[i : i + 2] for i in range(0, 8, 2)],
                annotation_basis="CRPD original author type/text; corner order unmodified",
            )
        )
    # Keep author annotations intact; the general rules below decide scene admission.
    return plates


def paired_label(relative):
    parts = list(relative.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def reasons(plates):
    hits = set()
    for plate in plates:
        if not plate["text"].strip():
            hits.add("missing-plate-text")
        if plate["color"] == "white":
            hits.add("white")
        if plate["layout"] in ("double", "double_2_5"):
            hits.add("double-row")
        hits.update("character:" + c for c in SPECIAL & set(plate["text"]))
        hits.update("character:" + c for c in set(plate["text"]) - ORDINARY_CHARACTERS)
        text = plate["text"]
        if len(text) not in (7, 8):
            hits.add("invalid-text-length")
        if text and not (
            len(text) >= 2
            and text[0] in PROVINCES[:31]
            and text[1] in LETTERS[:-1]
            and all(c in set(LETTERS[:-1]) | set("0123456789") for c in text[2:])
        ):
            hits.add("invalid-text-positions")
        if plate["color"] in ("blue", "yellow", "green") and len(text) != (
            8 if plate["color"] == "green" else 7
        ):
            hits.add("color-text-length-mismatch")
    return sorted(hits)


def safe_file(root, relative):
    path = root / relative
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Symlink or escaping input: {relative}")
    return path


def scan(sources, extra_exclusions=None, near_cache=None):
    if extra_exclusions is not None:
        raise ValueError("Rule-based filtering only; no extra exclusions or fixed index lists")
    records = []
    for family, root in sorted(sources.items()):
        if not root.is_dir():
            raise ValueError(f"Missing dataset root: {family}: {root}")
        images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        print(f"Scanning {family}: {len(images)} original images", file=sys.stderr, flush=True)
        if not images:
            raise ValueError(f"No images found: {family}: {root}")
        paired = set()
        for path in images:
            relative = path.relative_to(root)
            safe_file(root, relative)
            label = paired_label(relative) if family == "crpd" else None
            try:
                plates = (
                    crpd_plates(safe_file(root, label))
                    if label
                    else ccpd_plate(relative, green=family == "ccpd-green")
                )
            except (ValueError, IndexError, OSError) as error:
                raise ValueError(f"Invalid annotation {family}/{relative}: {error}") from error
            if label:
                paired.add(label)
            exclusions = reasons(plates)
            try:
                width, height = image_dimensions(path)
            except (ValueError, OSError, struct.error) as error:
                with path.open("rb") as stream:
                    apple_double = stream.read(8) == b"\x00\x05\x16\x07\x00\x02\x00\x00"
                if not apple_double:
                    raise ValueError(
                        f"Invalid image header {family}/{relative}: {error}"
                    ) from error
                width, height = None, None
                exclusions.append("non-image-appledouble-resource")
            if width is not None and any(
                not (0 <= x <= width - 1 and 0 <= y <= height - 1)
                for plate in plates
                for x, y in plate.get("quad", plate.get("raw_quad", []))
            ):
                exclusions.append("corners-out-of-bounds")
            if family == "crpd" and not plates:
                exclusions.append("empty-annotation")
            if any(
                quality_module().invalid_geometry(p.get("quad", p.get("raw_quad"))) for p in plates
            ):
                exclusions.append("invalid-quad-geometry")
            records.append(
                dict(
                    id=family + "/" + relative.as_posix(),
                    dataset=family,
                    path=relative.as_posix(),
                    sha256=file_sha(path),
                    bytes=path.stat().st_size,
                    source_dimensions=[width, height],
                    label_path=label.as_posix() if label else None,
                    label_sha256=file_sha(root / label) if label else None,
                    plates=plates,
                    exclude_reasons=exclusions,
                    annotation_status="complete"
                    if plates and all(p.get("text_known", True) for p in plates)
                    else ("confirmed_negative" if family != "crpd" and not plates else "partial"),
                )
            )
            if len(records) % 10000 == 0:
                print(f"Hashed original images: {len(records)}", file=sys.stderr, flush=True)
        if family == "crpd":
            orphans = [
                p.relative_to(root).as_posix()
                for p in root.rglob("*.txt")
                if "labels" in p.relative_to(root).parts and p.relative_to(root) not in paired
            ]
            if orphans:
                raise ValueError(f"Unpaired CRPD labels: {orphans[:5]}")
    quality_module().exclude_conflicts(records)
    quality_module().near_duplicates(records, sources, cache_path=near_cache)
    # Reject the same bytes everywhere if any original annotation marks them out of scope.
    # Kept sibling plates in a multi-plate scene are never turned into false negatives.
    blocked = {}
    for row in records:
        if row["exclude_reasons"]:
            blocked.setdefault(row["sha256"], set()).update(row["exclude_reasons"])
    for row in records:
        row["exclude_reasons"] = sorted(blocked.get(row["sha256"], ()))
    return sorted(records, key=lambda r: r["id"])


def run(sources, output, delete=False, expected_inventory=None, extra_exclusions=None):
    output = output.resolve()
    roots = [p.resolve() for p in sources.values()]
    if any(output.is_relative_to(root) or root.is_relative_to(output) for root in roots):
        raise ValueError("Audit output and raw roots must be separate directory trees")
    if any(
        a.is_relative_to(b) or b.is_relative_to(a)
        for i, a in enumerate(roots)
        for b in roots[i + 1 :]
    ):
        raise ValueError("Dataset roots must not overlap")
    if output.exists():
        raise FileExistsError("Choose a fresh audit output; previous evidence is preserved")
    records = scan(sources, extra_exclusions, output.with_name(output.name + "-near-cache.sqlite3"))
    inventory_sha = digest(records)
    if expected_inventory is not None and inventory_sha != expected_inventory:
        raise ValueError("Local/cloud original inventory mismatch; no deletion performed")
    output.mkdir(parents=True)
    kept = [r for r in records if not r["exclude_reasons"]]
    excluded = [r for r in records if r["exclude_reasons"]]
    for name, rows in [("inventory", records), ("kept", kept), ("excluded", excluded)]:
        (output / f"{name}.jsonl").write_text(
            "".join(encoded(r) + "\n" for r in rows), encoding="utf-8"
        )
    summary = dict(
        schema="raw-ordinary-filter-1",
        policy=POLICY,
        prior_manual_exclusions_used=False,
        explicit_exclusions_sha256=None,
        explicit_exclusions_count=0,
        inventory_sha256=inventory_sha,
        kept_sha256=digest(kept),
        counts=dict(total=len(records), kept=len(kept), excluded=len(excluded)),
        by_dataset={
            family: dict(
                Counter(
                    "excluded" if r["exclude_reasons"] else "kept"
                    for r in records
                    if r["dataset"] == family
                )
            )
            for family in sorted(sources)
        },
        exclusion_reason_counts=dict(
            Counter(reason for r in excluded for reason in r["exclude_reasons"])
        ),
        near_duplicate_method=quality_module().NEAR_METHOD,
        near_duplicate_environment=quality_module().environment(),
        near_duplicate_scope=(
            "All unique source rasters before splitting; "
            "both matching scenes and byte-copy siblings excluded"
        ),
        near_duplicate_limitations=(
            "Full frame and center90/80/corner80 crop windows; "
            "not exhaustive for arbitrary crops/warps"
        ),
        rule=(
            "whole source scene: white, double-row, any character outside vocabulary65, "
            "empty CRPD annotation "
            "or any missing plate text or any corner outside [0,width-1] x [0,height-1]; "
            "invalid text length/positions/color-length, invalid quad, "
            "conflicting byte-copy labels, "
            "or verified perceptual near duplicates; byte-identical copies follow; "
            "official CCPD negatives retained"
        ),
        images_decoded=True,
        image_headers_read=True,
        images_resized=False,
        audit_only_fingerprint_views_resized=True,
        deletion_requested=delete,
        source_color_basis=(
            "CRPD author type3; CCPD blue/CCPD-green green by original source family"
        ),
    )
    write_json(output / "summary.json", summary)
    if delete:
        # Verify ALL targets again before the first unlink. Persist each completed unlink.
        targets = {}
        for row in excluded:
            for key, hash_key in [("path", "sha256"), ("label_path", "label_sha256")]:
                if row[key]:
                    target = safe_file(sources[row["dataset"]], row[key])
                    if file_sha(target) != row[hash_key]:
                        raise ValueError(f"Input changed before deletion: {row['id']}")
                    targets[target] = dict(id=row["id"], path=row[key], sha256=row[hash_key])
        with (output / "deleted.jsonl").open("x", encoding="utf-8") as stream:
            for target, receipt in targets.items():
                target.unlink()
                stream.write(encoded(receipt) + "\n")
                stream.flush()
        write_json(output / "delete-completed.json", dict(files=len(targets), completed=True))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for family in ("ccpd", "crpd", "ccpd-green"):
        parser.add_argument("--" + family, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--delete", action="store_true", help="Delete excluded images and CRPD labels"
    )
    parser.add_argument("--expected-inventory-sha256")
    parser.add_argument("--extra-exclusions", type=Path)
    args = parser.parse_args()
    sources = {f: getattr(args, f.replace("-", "_")) for f in ("ccpd", "crpd", "ccpd-green")}
    sources = {f: p.resolve() for f, p in sources.items() if p is not None}
    if not sources:
        parser.error("Supply at least one original dataset root")
    print(
        encoded(
            run(
                sources,
                args.output,
                args.delete,
                args.expected_inventory_sha256,
                args.extra_exclusions,
            )
        )
    )


if __name__ == "__main__":
    main()
