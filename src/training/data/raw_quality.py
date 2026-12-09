"""Reproducible scene quality checks; no model, relabeling or training-image resize."""

import base64
import hashlib
import json
import math
import sqlite3
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NEAR_METHOD = "phash64-r2-dhash128-r6-rgb32-mae4-p99-24-audit160-crops-v2"


def environment():
    import cv2
    import numpy as np
    import PIL

    return dict(
        method=NEAR_METHOD, opencv=cv2.__version__, numpy=np.__version__, pillow=PIL.__version__
    )


def ordered_quad(points):
    q = [tuple(map(float, p)) for p in points]
    if len(q) != 4 or any(len(p) != 2 or not all(map(math.isfinite, p)) for p in q):
        raise ValueError("Four finite xy corners required")
    cx, cy = (sum(p[k] for p in q) / 4 for k in (0, 1))
    q.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    start = min(range(4), key=lambda i: (sum(q[i]), q[i]))
    return q[start:] + q[:start]


def invalid_geometry(points):
    q = ordered_quad(points)
    edges = [(q[(i + 1) % 4][0] - q[i][0], q[(i + 1) % 4][1] - q[i][1]) for i in range(4)]
    crosses = [a[0] * b[1] - a[1] * b[0] for a, b in zip(edges, edges[1:] + edges[:1], strict=True)]
    area = abs(sum(q[i][0] * q[(i + 1) % 4][1] - q[i][1] * q[(i + 1) % 4][0] for i in range(4))) / 2
    return (
        any(c <= 1e-6 for c in crosses)
        or area < 1
        or q[0][1] + q[1][1] >= q[2][1] + q[3][1]
        or q[0][0] + q[3][0] >= q[1][0] + q[2][0]
    )


def annotation_signature(row):
    # Ignore target-line order and corner permutation, but never coordinate differences.
    return sorted(
        (p["text"], p["color"], p["layout"], sorted(map(tuple, p.get("quad", p.get("raw_quad")))))
        for p in row["plates"]
    )


def exclude_conflicts(records):
    signatures, blocked = {}, set()
    for r in records:
        sig = annotation_signature(r)
        if r["sha256"] in signatures and signatures[r["sha256"]] != sig:
            blocked.add(r["sha256"])
        else:
            signatures[r["sha256"]] = sig
    for r in records:
        if r["sha256"] in blocked:
            r["exclude_reasons"].append("byte-copy-annotation-conflict")


def fingerprint(task):
    import cv2
    import numpy as np
    from PIL import Image

    sha, path = task
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
        raise ValueError(f"Source bytes changed during near-duplicate audit: {path}")
    with Image.open(path) as source:
        # No EXIF transpose: labels refer to the stored raster.
        source.load()  # Fail on corrupt data; never silently skip an image.
        image = source.convert("RGB")
    w, h = image.size
    boxes = [(0, 0, w, h)]
    # Full frame, center 90%/80%, and four corner-anchored 80% windows.
    for scale, anchors in (
        (0.9, ((0.5, 0.5),)),
        (0.8, ((0.5, 0.5), (0, 0), (1, 0), (0, 1), (1, 1))),
    ):
        cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
        for ax, ay in anchors:
            x, y = round((w - cw) * ax), round((h - ch) * ay)
            box = (x, y, x + cw, y + ch)
            if box not in boxes:
                boxes.append(box)
    # One audit-only reduction avoids seven repeated native-scale resamplings.
    audit = image.resize((160, 160), Image.Resampling.LANCZOS)
    variants = []
    for box in boxes:
        audit_box = tuple(round(v * 160 / (w if i % 2 == 0 else h)) for i, v in enumerate(box))
        crop = audit.crop(audit_box)
        gray = np.asarray(crop.convert("L").resize((32, 32), Image.Resampling.LANCZOS))
        coeff = cv2.dct(gray.astype(np.float32))[:8, :8].flatten()
        bits = coeff > np.median(coeff[1:])
        bits[0] = False
        phash = int.from_bytes(np.packbits(bits).tobytes(), "big")
        small = np.asarray(crop.convert("L").resize((17, 8), Image.Resampling.LANCZOS))
        dhash = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
        rgb = np.asarray(crop.resize((32, 32), Image.Resampling.LANCZOS)).tobytes()
        variants.append([list(box), phash, dhash, base64.b64encode(zlib.compress(rgb)).decode()])
    return sha, json.dumps(variants, separators=(",", ":"))


def near_duplicates(records, sources, cache_path=None, workers=4):
    """Exclude BOTH members of every verified match, including byte-copy siblings.

    All unique originals are inspected before splitting (including future TEST).
    Audit-only reduced views never become model inputs. Crop detection is bounded
    to the seven documented windows; arbitrary transformations are not exhaustive.
    """
    import cv2
    import numpy as np
    import PIL

    cv2.setNumThreads(1)
    unique = {}
    for r in records:
        if "non-image-appledouble-resource" not in r["exclude_reasons"]:
            unique.setdefault(r["sha256"], r)
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(cache_path) if cache_path else ":memory:")
    db.execute("CREATE TABLE IF NOT EXISTS meta (identity TEXT)")
    identity = json.dumps([NEAR_METHOD, cv2.__version__, np.__version__, PIL.__version__])
    previous = db.execute("SELECT identity FROM meta").fetchone()
    if previous and previous[0] != identity:
        raise ValueError("Near-duplicate cache software/method changed; choose a fresh cache")
    if not previous:
        db.execute("INSERT INTO meta VALUES (?)", (identity,))
    db.execute("CREATE TABLE IF NOT EXISTS fingerprints (sha TEXT PRIMARY KEY, value TEXT)")
    cached = {r[0] for r in db.execute("SELECT sha FROM fingerprints")}
    tasks = [
        (s, str(sources[r["dataset"]] / r["path"])) for s, r in unique.items() if s not in cached
    ]
    print(
        f"Near-duplicate fingerprints: {len(unique) - len(tasks)}/{len(unique)} cached",
        file=sys.stderr,
        flush=True,
    )
    if tasks:
        # Bounded submissions avoid hundreds of thousands of pending Future objects.
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for start in range(0, len(tasks), 500):
                for sha, value in pool.map(fingerprint, tasks[start : start + 500]):
                    db.execute("INSERT INTO fingerprints VALUES (?,?)", (sha, value))
                db.commit()
                i = min(start + 500, len(tasks))
                if i % 5000 == 0 or i == len(tasks):
                    completed = len(unique) - len(tasks) + i
                    print(
                        f"Near-duplicate fingerprints: {completed}/{len(unique)}",
                        file=sys.stderr,
                        flush=True,
                    )
        db.commit()
    # Three disjoint bands guarantee candidate retrieval for every <=2-bit pHash pair.
    bands = ((0, 21), (21, 21), (42, 22))
    index = defaultdict(list)
    full = []
    keys = list(unique)
    for i, sha in enumerate(keys):
        v = json.loads(
            db.execute("SELECT value FROM fingerprints WHERE sha=?", (sha,)).fetchone()[0]
        )[0]
        full.append(v[:3])
        for b, (shift, size) in enumerate(bands):
            index[(b, (v[1] >> shift) & ((1 << size) - 1))].append(i)
    matched, witnesses = set(), defaultdict(list)
    pair_count = 0
    # Stream queries from disk: do not retain all thumbnails in memory.
    for i, sha in enumerate(keys):
        variants = json.loads(
            db.execute("SELECT value FROM fingerprints WHERE sha=?", (sha,)).fetchone()[0]
        )
        for v in variants:
            candidates = set()
            for b, (shift, size) in enumerate(bands):
                candidates.update(index.get((b, (v[1] >> shift) & ((1 << size) - 1)), ()))
            rgb = None
            for j in sorted(candidates):
                if i == j or (v is variants[0] and j <= i):
                    continue
                other = full[j]
                if (v[1] ^ other[1]).bit_count() > 2 or (v[2] ^ other[2]).bit_count() > 6:
                    continue
                a, b = v[0], other[0]
                ratio = ((a[2] - a[0]) / (a[3] - a[1])) / ((b[2] - b[0]) / (b[3] - b[1]))
                if abs(math.log(ratio)) > 0.01:
                    continue
                if rgb is None:
                    rgb = np.frombuffer(zlib.decompress(base64.b64decode(v[3])), np.uint8).astype(
                        np.int16
                    )
                target = json.loads(
                    db.execute("SELECT value FROM fingerprints WHERE sha=?", (keys[j],)).fetchone()[
                        0
                    ]
                )[0]
                target_rgb = np.frombuffer(
                    zlib.decompress(base64.b64decode(target[3])), np.uint8
                ).astype(np.int16)
                delta = np.abs(rgb - target_rgb)
                mae, p99 = float(delta.mean()), float(np.quantile(delta, 0.99))
                if mae > 4 or p99 > 24:
                    continue
                matched.update((sha, keys[j]))
                pair_count += 1
                for left, right in ((sha, keys[j]), (keys[j], sha)):
                    if len(witnesses[left]) < 3:
                        witnesses[left].append(
                            dict(
                                other_sha256=right, query_sha256=sha, query_box=a, mae=mae, p99=p99
                            )
                        )
        if (i + 1) % 10000 == 0:
            print(
                f"Near-duplicate comparisons: {i + 1}/{len(keys)}; matched hashes={len(matched)}",
                file=sys.stderr,
                flush=True,
            )
    for r in records:
        if r["sha256"] in matched:
            r["exclude_reasons"].append("near-duplicate-scene")
            r["near_duplicate_witnesses"] = witnesses[r["sha256"]]
    db.close()
    return dict(
        method=NEAR_METHOD,
        software=json.loads(identity)[1:],
        unique_images=len(keys),
        matched_hashes=len(matched),
        directed_window_matches=pair_count,
    )
