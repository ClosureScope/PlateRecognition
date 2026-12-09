"""Deterministic grouped, three-stratum 8:1:1 splitting of single-row raw scenes."""

import argparse
import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

SPLITS = ("train", "val", "test")
RATIOS = (0.8, 0.1, 0.1)
STRATA = ("blue", "yellow-single", "green")
ALGORITHM = "grouped-three-strata-single-row-greedy-v2"
FILTER_POLICY = "raw-single-row-quality-neardup-rules-v8"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    """Hash canonical JSON incrementally, including disk-backed row sequences."""
    h = hashlib.sha256()
    for chunk in canonical_chunks(value):
        h.update(chunk.encode("utf-8"))
    return h.hexdigest()


def canonical_chunks(value):
    if isinstance(value, dict):
        yield "{"
        for i, key in enumerate(sorted(value)):
            if i:
                yield ","
            yield encoded(key) + ":"
            yield from canonical_chunks(value[key])
        yield "}"
    elif isinstance(value, (Sequence, Iterator)) and not isinstance(value, (str, bytes)):
        yield "["
        for i, row in enumerate(value):
            if i:
                yield ","
            yield from canonical_chunks(row)
        yield "]"
    else:
        yield encoded(value)


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path):
    return list(iter_rows(path))


def iter_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def features(row):
    result = Counter(images=1)
    for p in row["plates"]:
        color = p["color"]
        if p["layout"] != "single":
            raise ValueError("Only single-row plates are admitted; refilter original scenes")
        if color == "yellow":
            key = "yellow-single"
        elif color in ("blue", "green"):
            key = color
        else:
            raise ValueError("Out-of-scope color in filtered input")
        if set(p["text"]) & set("警学挂"):
            raise ValueError("Special character in filtered input")
        result[key] += 1
    return result


def group_rows(rows):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, row in enumerate(rows):
        keys = [("sha256", row["sha256"])]
        keys += [
            ("text", unicodedata.normalize("NFC", p["text"]).strip())
            for p in row["plates"]
            if p.get("text_known", True) and p["text"].strip()
        ]
        for key in keys:
            if key in owner:
                a, b = find(i), find(owner[key])
                parent[max(a, b)] = min(a, b)
            else:
                owner[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    return list(groups.values())


def assign(rows, seed=2607):
    if not rows:
        raise ValueError("Cannot split an empty manifest")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source ID")
    if any(r.get("exclude_reasons") for r in rows):
        raise ValueError("Excluded scene in filtered input")
    rows = sorted(rows, key=lambda r: r["id"])
    totals = sum((features(r) for r in rows), Counter())
    groups = group_rows(rows)
    vectors = [(g, sum((features(r) for r in g), Counter())) for g in groups]
    keys = ("images", *STRATA)

    def priority(item):
        g, vector = item
        # Allocate groups containing a substantial share of rare types first.
        rarity = max(vector[k] / totals[k] for k in keys if totals[k])
        tie = digest(dict(seed=seed, ids=[r["id"] for r in g]))
        return (-rarity, -len(g), tie)

    current = [Counter() for _ in SPLITS]
    result = []
    for group, vector in sorted(vectors, key=priority):
        costs = []
        for i, ratio in enumerate(RATIOS):
            cost = math.fsum(
                (
                    (current[i][k] + vector[k] - ratio * totals[k]) ** 2
                    - (current[i][k] - ratio * totals[k]) ** 2
                )
                / max(ratio * totals[k], 1)
                for k in keys
                if totals[k]
            )
            costs.append(cost)
        chosen = min(range(3), key=lambda i: (costs[i], i))
        current[chosen].update(vector)
        group_id = digest([r["id"] for r in group])
        result.extend(dict(r, split=SPLITS[chosen], group_id=group_id) for r in group)
    result.sort(key=lambda r: r["id"])
    return result, dict(
        totals={k: totals[k] for k in keys},
        groups=len(groups),
        largest_group=max(map(len, groups)),
        by_split={s: {k: current[i][k] for k in keys} for i, s in enumerate(SPLITS)},
        target_ratios=dict(zip(SPLITS, RATIOS, strict=True)),
        actual_ratios={
            s: {k: current[i][k] / totals[k] if totals[k] else None for k in keys}
            for i, s in enumerate(SPLITS)
        },
        absent_strata=[k for k in STRATA if not totals[k]],
        grouping="exact image SHA256 or same known plate text, transitive whole-scene components",
        limitation="Grouped constraints can prevent exact ratios; near duplicates are not detected",
    )


def audit(result):
    seen = {}
    ids = set()
    for row in result:
        if row.get("exclude_reasons"):
            raise ValueError("Excluded scene in split")
        if row["id"] in ids or row["split"] not in SPLITS:
            raise ValueError("Duplicate ID or invalid split")
        ids.add(row["id"])
        features(row)
        for kind, value in [("sha256", row["sha256"]), ("group", row["group_id"])] + [
            ("text", unicodedata.normalize("NFC", p["text"]).strip())
            for p in row["plates"]
            if p.get("text_known", True) and p["text"].strip()
        ]:
            if seen.setdefault((kind, value), row["split"]) != row["split"]:
                raise ValueError(f"Cross-split leakage: {kind} {value}")


def build(filter_dir, output, seed=2607, expected_inventory=None):
    summary = json.loads((filter_dir / "summary.json").read_text(encoding="utf-8"))
    inventory = read_rows(filter_dir / "inventory.jsonl")
    kept = [r for r in inventory if not r["exclude_reasons"]]
    if (
        summary["policy"] != FILTER_POLICY
        or summary["prior_manual_exclusions_used"]
        or summary.get("explicit_exclusions_count", 0) != 0
    ):
        raise ValueError(
            "Expected current single-row filter policy; rerun filtering, do not reuse old audits"
        )
    if digest(inventory) != summary["inventory_sha256"] or digest(kept) != summary["kept_sha256"]:
        raise ValueError("Filter inventory hash mismatch")
    # Compare a row at a time instead of keeping two copies of a full raw dataset in RAM.
    with (filter_dir / "kept.jsonl").open(encoding="utf-8") as stream:
        for expected in kept:
            line = stream.readline()
            if not line or json.loads(line) != expected:
                raise ValueError("Filter inventory hash mismatch: kept rows changed")
        if stream.read().strip():
            raise ValueError("Kept rows differ from original inventory decisions")
    if expected_inventory is not None and expected_inventory != summary["inventory_sha256"]:
        raise ValueError("Local/cloud inventory mismatch; refusing to create a different split")
    result, stats = assign(kept, seed)
    audit(result)
    manifest = dict(
        schema="raw-ordinary-split-1",
        filter_policy=FILTER_POLICY,
        algorithm=ALGORITHM,
        seed=seed,
        inventory_sha256=summary["inventory_sha256"],
        kept_sha256=summary["kept_sha256"],
        records_sha256=digest(result),
        statistics=stats,
        files={s: f"{s}.jsonl" for s in SPLITS},
        image_preprocessing="none; native source bytes preserved",
        manual_exclusions_used=False,
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [("all", result)] + [
        (s, [r for r in result if r["split"] == s]) for s in SPLITS
    ]:
        (output / f"{name}.jsonl").write_text(
            "".join(encoded(r) + "\n" for r in rows), encoding="utf-8"
        )
    (output / "manifest.json").write_text(encoded(manifest) + "\n", encoding="utf-8")
    return manifest


def verify(split_dir, sources, expected_manifest=None):
    path = split_dir / "manifest.json"
    if expected_manifest is not None and file_sha(path) != expected_manifest:
        raise ValueError("Split manifest differs from pinned local/cloud reference")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    result = read_rows(split_dir / "all.jsonl")
    if (
        manifest["algorithm"] != ALGORITHM
        or manifest.get("filter_policy") != FILTER_POLICY
        or digest(result) != manifest["records_sha256"]
    ):
        raise ValueError("Split records hash mismatch")
    audit(result)
    for split in SPLITS:
        if read_rows(split_dir / f"{split}.jsonl") != [r for r in result if r["split"] == split]:
            raise ValueError(f"Split file changed: {split}")
    for row in result:
        if row["dataset"] not in sources:
            raise ValueError(f"Missing raw root: {row['dataset']}")
        root = sources[row["dataset"]].resolve()
        for key, hash_key in [("path", "sha256"), ("label_path", "label_sha256")]:
            if row[key] is None:
                continue
            path = root / row[key]
            if not path.resolve().is_relative_to(root) or path.is_symlink():
                raise ValueError("Escaping split member")
            if file_sha(path) != row[hash_key]:
                raise ValueError(f"Source bytes differ: {row['id']}: {key}")
    return dict(
        state="verified", records=len(result), manifest_sha256=file_sha(split_dir / "manifest.json")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("build")
    create.add_argument("--filter-dir", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--seed", type=int, default=2607)
    create.add_argument("--expected-inventory-sha256")
    check = sub.add_parser("verify")
    check.add_argument("--split-dir", type=Path, required=True)
    check.add_argument("--expected-manifest-sha256")
    for family in ("ccpd", "crpd", "ccpd-green"):
        check.add_argument("--" + family, type=Path)
    args = parser.parse_args()
    if args.command == "build":
        value = build(args.filter_dir, args.output, args.seed, args.expected_inventory_sha256)
    else:
        sources = {f: getattr(args, f.replace("-", "_")) for f in ("ccpd", "crpd", "ccpd-green")}
        value = verify(
            args.split_dir, {f: p for f, p in sources.items() if p}, args.expected_manifest_sha256
        )
    print(encoded(value))


if __name__ == "__main__":
    main()
