"""Original annotation policy, deletion integrity, stratification and cloud reproducibility."""

import importlib.util
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import pytest


def load(name):
    path = Path(__file__).parents[1] / f"src/training/data/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scope = load("raw_scope")
split = load("split_raw")


def test_v5_excludes_outside_vocabulary_and_identical_scene_copies(tmp_path):
    from plate_recognition.recognition.sequence.native import ORDINARY_VOCABULARY

    assert scope.ORDINARY_CHARACTERS == set(ORDINARY_VOCABULARY)
    root = tmp_path / "crpd"
    crpd(root, "bad", [(0, "川AU字572")])
    crpd(root, "copy", [(0, "川AU1572")])
    shutil.copyfile(root / "train/images/bad.jpg", root / "train/images/copy.jpg")
    records = scope.scan({"crpd": root})
    assert len(records) == 2
    assert all("character:字" in row["exclude_reasons"] for row in records)


def image(root, name, content=None):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    rng = random.Random(name)
    Image.frombytes("RGB", (20, 12), rng.randbytes(20 * 12 * 3)).save(path, format="PNG")
    with path.open("ab") as stream:
        stream.write(content or name.encode())
    return path


def crpd(root, name, labels):
    image(root, f"train/images/{name}.jpg")
    path = root / f"train/labels/{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(f"0 0 10 0 10 5 0 5 {kind} {text}" for kind, text in labels), encoding="utf-8-sig"
    )
    return path


def ccpd_name(province=0, green=False):
    indices = [province, 0, 1, 2, 3, 4, 5] + ([6] if green else [])
    return "001-0_0-0&0_10&5-10&5_0&5_0&0_10&0-" + "_".join(map(str, indices)) + "-0-0.jpg"


@pytest.mark.parametrize("point", [(-0.1, 0), (0, -1), (20, 0), (0, 12), (19.01, 0), (0, 11.01)])
def test_outside_corner_excludes_whole_multiplate_scene_and_copies(tmp_path, point):
    root = tmp_path / "crpd"
    label = crpd(root, "bad", [(0, "京A12345"), (1, "京B12345")])
    with label.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{point[0]} {point[1]} 10 0 10 5 0 5 0 京C12345")
    crpd(root, "copy", [(0, "京D12345")])
    shutil.copyfile(root / "train/images/bad.jpg", root / "train/images/copy.jpg")
    rows = scope.scan({"crpd": root})
    assert all("corners-out-of-bounds" in r["exclude_reasons"] for r in rows)
    assert len(rows[0]["plates"]) == 3  # Preserve all original targets, no clipping.
    assert rows[0]["plates"][-1]["raw_quad"][0] == list(point)


def test_exact_pixel_boundaries_and_official_negatives_remain_valid(tmp_path):
    root = tmp_path / "crpd"
    label = crpd(root, "edge", [(0, "京A12345")])
    label.write_text("0 0 19 0 19 11 0 11 0 京A12345")
    negative = tmp_path / "ccpd"
    image(negative, "ccpd_np/negative.jpg")
    rows = scope.scan({"crpd": root, "ccpd": negative})
    assert all(not r["exclude_reasons"] and r["source_dimensions"] == [20, 12] for r in rows)
    assert rows[0]["annotation_status"] == "confirmed_negative"


@pytest.mark.parametrize("family", ["ccpd", "ccpd-green"])
@pytest.mark.parametrize("outside", ["20&5", "-1&5", "10&-1"])
def test_ccpd_filename_corner_outside_source(tmp_path, family, outside):
    root = tmp_path / family
    name = ccpd_name(green=family == "ccpd-green").replace(
        "10&5_0&5_0&0_10&0", outside + "_0&5_0&0_10&0"
    )
    image(root, name)
    assert scope.scan({family: root})[0]["exclude_reasons"] == ["corners-out-of-bounds"]


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "BMP"])
def test_dimensions_from_original_headers(tmp_path, fmt):
    from PIL import Image

    path = tmp_path / "source"
    Image.new("RGB", (37, 23)).save(path, format=fmt)
    assert scope.image_dimensions(path) == (37, 23)


def test_invalid_header_aborts_before_audit_or_deletion(tmp_path):
    root = tmp_path / "crpd"
    crpd(root, "bad", [(0, "京A12345")])
    (root / "train/images/bad.jpg").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Invalid image header"):
        scope.run({"crpd": root}, tmp_path / "audit", delete=True)
    assert not (tmp_path / "audit").exists()
    assert (root / "train/images/bad.jpg").exists()


def test_scope_excludes_double_whole_scene_and_byte_identical_copies(tmp_path):
    raw = tmp_path / "raw"
    crpd(raw, "ordinary", [(0, "京A12345")])
    crpd(raw, "double", [(2, "沪B12345")])
    crpd(raw, "sibling", [(0, "粤A12345"), (3, "京C12345")])
    for c in "警学挂":
        crpd(raw, c, [(1, "京A1234" + c)])
    crpd(raw, "mixed-double", [(0, "苏A12345"), (2, "沪C12345")])
    crpd(raw, "copy", [(0, "浙A12345")])
    shutil.copyfile(raw / "train/images/double.jpg", raw / "train/images/copy.jpg")
    output = tmp_path / "audit"
    result = scope.run({"crpd": raw}, output)
    assert result["counts"] == dict(total=8, kept=1, excluded=7)
    assert result["prior_manual_exclusions_used"] is False
    assert len(list(raw.rglob("*.jpg"))) == 8  # Audit leaves originals intact.
    kept = split.read_rows(output / "kept.jsonl")
    assert {r["path"] for r in kept} == {"train/images/ordinary.jpg"}
    assert kept[0]["plates"][0]["color"] == "blue"
    excluded = split.read_rows(output / "excluded.jsonl")
    for name in ("double", "mixed-double", "copy"):
        row = next(r for r in excluded if r["path"] == f"train/images/{name}.jpg")
        assert "double-row" in row["exclude_reasons"]
    assert result["policy"] == scope.POLICY


def test_delete_removes_image_and_label_keeps_original_bytes(tmp_path):
    raw = tmp_path / "raw"
    crpd(raw, "keep", [(1, "京A12345")])
    crpd(raw, "drop", [(3, "京B12345")])
    before = scope.file_sha(raw / "train/images/keep.jpg")
    scope.run({"crpd": raw}, tmp_path / "audit", delete=True)
    assert scope.file_sha(raw / "train/images/keep.jpg") == before
    assert not (raw / "train/images/drop.jpg").exists()
    assert not (raw / "train/labels/drop.txt").exists()
    assert json.loads((tmp_path / "audit/delete-completed.json").read_text())["files"] == 2
    assert len(split.read_rows(tmp_path / "audit/deleted.jsonl")) == 2


@pytest.mark.parametrize("special_index", [31, 32])
def test_ccpd_special_province_indices(special_index):
    p = scope.ccpd_plate(Path(ccpd_name(special_index)))
    assert ("character:警" if special_index == 31 else "character:学") in scope.reasons(p)


def test_ccpd_green_and_explicit_negative():
    assert scope.ccpd_plate(Path(ccpd_name(green=True)), green=True)[0]["color"] == "green"
    assert scope.ccpd_plate(Path("ccpd_np/0001.jpg")) == []
    with pytest.raises(ValueError):
        scope.ccpd_plate(Path("0001.jpg"))
    with pytest.raises(ValueError):
        scope.ccpd_plate(Path(ccpd_name()), green=True)


def test_duplicate_bytes_follow_excluded_scene(tmp_path):
    raw = tmp_path / "raw"
    crpd(raw, "special", [(3, "京A12345")])
    crpd(raw, "ordinary", [(0, "京B12345")])
    shutil.copyfile(raw / "train/images/special.jpg", raw / "train/images/ordinary.jpg")
    rows = scope.scan({"crpd": raw})
    assert all("white" in r["exclude_reasons"] for r in rows)


def test_missing_label_prevents_all_deletion(tmp_path):
    raw = tmp_path / "raw"
    crpd(raw, "white", [(3, "京A12345")])
    image(raw, "train/images/unpaired.jpg")
    with pytest.raises(ValueError, match="Invalid annotation"):
        scope.run({"crpd": raw}, tmp_path / "audit", delete=True)
    assert (raw / "train/images/white.jpg").exists()
    assert not (tmp_path / "audit").exists()


def test_empty_annotation_or_any_missing_text_excludes_whole_scene_by_rule(tmp_path):
    raw = tmp_path / "raw"
    label = crpd(raw, "missing-text", [(0, "京A12345")])
    label.write_text("0 0 10 0 10 5 0 5 0 京A12345\n0 0 10 0 10 5 0 5 1\n", encoding="utf-8")
    empty = crpd(raw, "empty", [(0, "京B12345")])
    empty.write_text("", encoding="utf-8")
    rows = scope.scan({"crpd": raw})
    assert len(rows) == 2
    assert all(r["annotation_status"] == "partial" and r["exclude_reasons"] for r in rows)
    assert rows[0]["plates"] == []
    assert rows[1]["plates"][1]["text_known"] is False
    assert rows[0]["exclude_reasons"] == ["empty-annotation"]
    assert "missing-plate-text" in rows[1]["exclude_reasons"]
    with pytest.raises(ValueError, match="Excluded scene"):
        split.assign(rows)


def test_nonempty_rules_do_not_depend_on_names_and_reject_fixed_lists(tmp_path):
    raw = tmp_path / "raw"
    entries = []
    for i in range(17):
        label = crpd(raw, f"missing{i}", [(0, f"京A{i:05}")])
        if i < 4:
            label.write_text("", encoding="utf-8")
        else:
            label.write_text("0 0 10 0 10 5 0 5 0\n", encoding="utf-8")
        path = f"train/images/missing{i}.jpg"
        entries.append(
            dict(
                dataset="crpd",
                path=path,
                sha256=scope.file_sha(raw / path),
                label_path=label.relative_to(raw).as_posix(),
                label_sha256=scope.file_sha(label),
                reason="user_excluded_missing_plate_text",
            )
        )
    crpd(raw, "keep", [(1, "京B12345")])
    policy = tmp_path / "explicit.json"
    scope.write_json(
        policy, dict(schema="final-raw-explicit-exclusions-1", count=17, exclusions=entries)
    )
    with pytest.raises(ValueError, match="no extra exclusions"):
        scope.run({"crpd": raw}, tmp_path / "refused", extra_exclusions=policy)
    result = scope.run({"crpd": raw}, tmp_path / "audit")
    assert result["policy"] == scope.POLICY
    assert result["explicit_exclusions_count"] == 0
    assert result["counts"] == dict(total=18, kept=1, excluded=17)
    split.build(tmp_path / "audit", tmp_path / "splits")
    # A repaired annotation becomes eligible without editing any index list.
    label = raw / entries[0]["label_path"]
    label.write_text("0 0 10 0 10 5 0 5 0 京C12345\n")
    repaired = next(r for r in scope.scan({"crpd": raw}) if r["path"] == entries[0]["path"])
    assert not repaired["exclude_reasons"]


def test_symlink_rejected(tmp_path):
    raw = tmp_path / "raw"
    crpd(raw, "x", [(0, "京A12345")])
    p = raw / "train/images/x.jpg"
    p.unlink()
    p.symlink_to(tmp_path / "outside.jpg")
    image(tmp_path, "outside.jpg")
    with pytest.raises(ValueError, match="Symlink"):
        scope.scan({"crpd": raw})


def test_orphan_label_and_overlapping_output_rejected(tmp_path):
    raw = tmp_path / "raw"
    label = crpd(raw, "x", [(0, "京A12345")])
    shutil.copyfile(label, label.with_name("unpaired.txt"))
    with pytest.raises(ValueError, match="Unpaired"):
        scope.scan({"crpd": raw})
    with pytest.raises(ValueError, match="separate"):
        scope.run({"crpd": raw}, raw / "audit")


def rows_per_type(n=100):
    rows = []
    for kind in split.STRATA:
        for i in range(n):
            color = kind.split("-")[0]
            rows.append(
                dict(
                    id=f"crpd/{kind}/{i}.jpg",
                    dataset="crpd",
                    path=f"{kind}/{i}.jpg",
                    sha256=scope.digest([kind, i]),
                    bytes=10,
                    label_path=None,
                    label_sha256=None,
                    exclude_reasons=[],
                    plates=[
                        dict(
                            color=color,
                            layout="single",
                            text=f"{kind}{i}",
                            text_known=True,
                        )
                    ],
                )
            )
    return rows


def test_three_types_stratified_eight_one_one_and_order_independent():
    rows = rows_per_type()
    result, stats = split.assign(rows)
    assert stats["by_split"] == {
        s: dict(images=n * 3, **dict.fromkeys(split.STRATA, n))
        for s, n in [("train", 80), ("val", 10), ("test", 10)]
    }
    random.Random(5).shuffle(rows)
    assert split.assign(rows) == (result, stats)
    split.audit(result)
    assert split.assign(rows, seed=2608)[0] != result


def test_transitive_text_and_image_groups_never_leak():
    rows = rows_per_type(10)
    rows[0]["plates"].append(dict(color="yellow", layout="single", text="shared"))
    rows[12]["plates"][0]["text"] = "shared"
    rows[22]["sha256"] = rows[12]["sha256"]
    rows[29]["plates"][0]["text"] = rows[22]["plates"][0]["text"]
    result, _ = split.assign(rows)
    assigned = {r["id"]: r for r in result}
    assert len({assigned[rows[i]["id"]]["split"] for i in [0, 12, 22, 29]}) == 1
    split.audit(result)


def test_local_cloud_artifacts_byte_identical_and_pinned_verification(tmp_path):
    local = tmp_path / "local"
    for i in range(40):
        crpd(local, str(i), [(i % 2, f"京A{i:05}")])
    crpd(local, "white", [(3, "京A99999")])
    cloud = tmp_path / "different-absolute-cloud-root"
    shutil.copytree(local, cloud)
    a = scope.run({"crpd": local}, tmp_path / "a")
    b = scope.run({"crpd": cloud}, tmp_path / "b")
    assert a["inventory_sha256"] == b["inventory_sha256"]
    split.build(tmp_path / "a", tmp_path / "as")
    split.build(tmp_path / "b", tmp_path / "bs", expected_inventory=a["inventory_sha256"])
    for name in ("manifest.json", "all.jsonl", "train.jsonl", "val.jsonl", "test.jsonl"):
        assert (tmp_path / "as" / name).read_bytes() == (tmp_path / "bs" / name).read_bytes()
    pin = scope.file_sha(tmp_path / "as/manifest.json")
    assert split.verify(tmp_path / "bs", {"crpd": cloud}, pin)["records"] == 40
    with pytest.raises(ValueError, match="inventory mismatch"):
        split.build(tmp_path / "b", tmp_path / "bad", expected_inventory="0" * 64)
    with pytest.raises(ValueError, match="pinned"):
        split.verify(tmp_path / "bs", {"crpd": cloud}, "0" * 64)
    (cloud / "train/labels/0.txt").write_text("changed")
    with pytest.raises(ValueError, match="Source bytes differ"):
        split.verify(tmp_path / "bs", {"crpd": cloud}, pin)


def test_tampering_split_rows_and_filter_decisions_is_rejected(tmp_path):
    raw = tmp_path / "raw"
    crpd(raw, "x", [(0, "京A12345")])
    scope.run({"crpd": raw}, tmp_path / "audit")
    split.build(tmp_path / "audit", tmp_path / "splits")
    (tmp_path / "splits/train.jsonl").write_text("")
    with pytest.raises(ValueError, match="Split file changed"):
        split.verify(tmp_path / "splits", {"crpd": raw})
    (tmp_path / "audit/kept.jsonl").write_text("")
    with pytest.raises(ValueError, match="inventory hash mismatch"):
        split.build(tmp_path / "audit", tmp_path / "bad")


def test_each_record_exactly_once_and_unknown_text_does_not_join_all_groups():
    rows = rows_per_type(20)
    for row in rows[:20]:
        row["plates"][0].update(text="O", text_known=False)
    result, stats = split.assign(rows)
    assert stats["groups"] == len(rows)
    assert Counter(r["id"] for r in result) == Counter(r["id"] for r in rows)
    assert set(r["split"] for r in result) == set(split.SPLITS)


def test_old_audit_and_out_of_scope_members_cannot_reenter_split(tmp_path):
    rows = rows_per_type(10)
    rows[0]["plates"].append(dict(color="yellow", layout="double_2_5", text="沪B12345"))
    with pytest.raises(ValueError, match="single-row"):
        split.assign(rows)
    raw = tmp_path / "raw"
    crpd(raw, "keep", [(0, "京A12345")])
    audit = tmp_path / "audit"
    scope.run({"crpd": raw}, audit)
    summary = json.loads((audit / "summary.json").read_text())
    summary["policy"] = "raw-ordinary-plus-crpd17-v2"
    scope.write_json(audit / "summary.json", summary)
    with pytest.raises(ValueError, match="current single-row"):
        split.build(audit, tmp_path / "splits")
    assert not (tmp_path / "splits").exists()
