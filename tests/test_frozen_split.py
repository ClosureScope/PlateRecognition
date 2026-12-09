"""Frozen source rejection and actual byte identity across independent source roots."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "frozen_split_test", ROOT / "scripts/data/frozen_split.py"
)
frozen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(frozen)


def test_frozen_core_and_reference_cannot_be_silently_changed(tmp_path):
    contract, reference = frozen.check_contract(runtime=True)
    files = [
        "configs/frozen-split-v8.json",
        contract["reference"],
        *reference["implementation_sha256"],
        *contract["lock_sha256"],
        *contract.get("support_implementation_sha256", {}),
    ]
    for name in files:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    frozen.check_contract(tmp_path, runtime=False)
    core = tmp_path / "src/training/data/split_raw.py"
    core.write_bytes(core.read_bytes() + b"\n# changed\n")
    with pytest.raises(ValueError, match="implementation changed"):
        frozen.check_contract(tmp_path, runtime=False)
    shutil.copyfile(ROOT / "src/training/data/split_raw.py", core)
    ref = tmp_path / contract["reference"]
    ref.write_bytes(ref.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="reference bytes changed"):
        frozen.check_contract(tmp_path, runtime=False)


def test_same_count_changed_membership_or_file_bytes_is_rejected(tmp_path):
    from plate_recognition.training.data import raw_scope, split_raw

    inventory = [
        dict(id="blue/a", exclude_reasons=[]),
        dict(id="yellow/b", exclude_reasons=["white"]),
    ]
    audit, split_dir = tmp_path / "audit", tmp_path / "split"
    audit.mkdir()
    split_dir.mkdir()
    kept, excluded = inventory[:1], inventory[1:]
    expected = dict(
        filter_policy=raw_scope.POLICY,
        input_counts=dict(total=2, kept=1, excluded=1),
        inventory_sha256=raw_scope.digest(inventory),
        kept_sha256=raw_scope.digest(kept),
    )
    assert frozen.digest_rows(iter(inventory)) == split_raw.digest(inventory)
    for name, rows in (("inventory", inventory), ("kept", kept), ("excluded", excluded)):
        (audit / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (audit / "summary.json").write_text(
        json.dumps(
            dict(
                policy=raw_scope.POLICY,
                deletion_requested=False,
                counts=expected["input_counts"],
                inventory_sha256=expected["inventory_sha256"],
                kept_sha256=expected["kept_sha256"],
            )
        )
    )
    for name in ("manifest.json", "all.jsonl", "train.jsonl", "val.jsonl", "test.jsonl"):
        (split_dir / name).write_text(name + "\n")
    expected["split_manifest_sha256"] = frozen.file_sha(split_dir / "manifest.json")
    expected["split_files_sha256"] = {
        name: frozen.file_sha(split_dir / name)
        for name in ("all.jsonl", "train.jsonl", "val.jsonl", "test.jsonl")
    }
    frozen.verify_products(audit, split_dir, expected)
    path = split_dir / "train.jsonl"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="file bytes differ"):
        frozen.verify_products(audit, split_dir, expected)
    path.write_bytes(original)
    (audit / "kept.jsonl").write_text(
        json.dumps(dict(id="blue/different", exclude_reasons=[])) + "\n"
    )
    with pytest.raises(ValueError, match="content differs"):
        frozen.verify_products(audit, split_dir, expected)


def test_remote_archive_staging_preserves_original_bytes_and_rejects_bad_payload(tmp_path):
    import hashlib
    import zipfile

    spec = importlib.util.spec_from_file_location(
        "stage_test", ROOT / "scripts/cloud/frozen_split_tasks.py"
    )
    staging = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staging)
    raw = tmp_path / "raw"
    (raw / "archives").mkdir(parents=True)
    (raw / "receipts").mkdir()
    archive = raw / "archives/CRPD.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("images/a.png", b"original raster bytes")
        z.writestr("labels/a.txt", b"original author annotation\r\n")
    entry = dict(
        filename="CRPD.zip",
        receipt="crpd.json",
        format="zip",
        member_root=".",
        files=2,
        bytes=archive.stat().st_size,
        sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    )
    (raw / "receipts/crpd.json").write_text(
        json.dumps(
            dict(
                sha256=entry["sha256"],
                bytes=entry["bytes"],
                archive_complete=True,
                extracted=True,
            )
        )
    )
    roots, _ = staging.stage_sources(
        raw, tmp_path / "staged", {"crpd": entry}, staging.extraction_helper(ROOT)
    )
    assert (Path(roots["crpd"]) / "images/a.png").read_bytes() == b"original raster bytes"
    assert (Path(roots["crpd"]) / "labels/a.txt").read_bytes() == b"original author annotation\r\n"
    shutil.copytree(Path(roots["crpd"]), raw / "crpd")
    (raw / "crpd/.ingestion-complete.json").write_text("{}")
    parallel, evidence = staging.stage_existing_sources(
        raw, tmp_path / "parallel", {"crpd": entry}, workers=2
    )
    assert (Path(parallel["crpd"]) / "images/a.png").read_bytes() == b"original raster bytes"
    assert (
        Path(parallel["crpd"]) / "labels/a.txt"
    ).read_bytes() == b"original author annotation\r\n"
    assert evidence["crpd"]["files"] == 2
    payload = archive.read_bytes()
    archive.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
    with pytest.raises(ValueError, match="archive payload differs"):
        staging.stage_sources(
            raw, tmp_path / "corrupt", {"crpd": entry}, staging.extraction_helper(ROOT)
        )


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_native_staging_rejects_escaping_members_before_extraction(tmp_path, kind):
    import io
    import tarfile
    import zipfile

    spec = importlib.util.spec_from_file_location(
        "unsafe_stage_test", ROOT / "scripts/cloud/frozen_split_tasks.py"
    )
    staging = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staging)
    path = tmp_path / "unsafe"
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("../escape.jpg", b"unsafe")
    else:
        with tarfile.open(path, "w") as z:
            member = tarfile.TarInfo("../escape.jpg")
            member.size = 6
            z.addfile(member, io.BytesIO(b"unsafe"))
    with pytest.raises(ValueError, match="Escaping"):
        staging.native_extract(path, tmp_path / "output", kind)
    assert not (tmp_path / "output").exists()
    assert not (tmp_path / "escape.jpg").exists()


def test_native_tar_staging_preserves_long_names_and_payload_bytes(tmp_path):
    import io
    import tarfile

    if not shutil.which("tar") or not shutil.which("xz"):
        pytest.skip("Native tar/xz are installed in the Modal CPU image")
    spec = importlib.util.spec_from_file_location(
        "native_tar_test", ROOT / "scripts/cloud/frozen_split_tasks.py"
    )
    staging = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staging)
    entries = {
        "CCPD2019/ccpd_base/" + "a" * 160 + ".jpg": bytes(range(256)),
        "labels/plate.txt": "京A12345\r\n".encode(),
    }
    path = tmp_path / "original.tar.xz"
    with tarfile.open(path, "w:xz") as archive:
        for name, payload in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    output = tmp_path / "out"
    assert staging.native_extract(path, output, "tar") == 2
    for name, payload in entries.items():
        assert (output / name).read_bytes() == payload
