"""Stage independently downloaded archives on container SSD without changing pixels."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath


def safe_member(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Escaping archive member: " + name)


def native_extract(archive, output, kind):
    """Validate every member before invoking native tools on a fresh private directory."""
    archive, output = Path(archive), Path(output)
    count = 0
    if kind == "zip":
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                safe_member(member.filename)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("ZIP symlink: " + member.filename)
                count += int(not member.is_dir())
        command = ["unzip", "-q", str(archive), "-d", str(output)]
    elif kind == "tar":
        with tarfile.open(archive, "r|*") as source:
            for member in source:
                safe_member(member.name)
                if not (member.isfile() or member.isdir()):
                    raise ValueError("Unsupported TAR member: " + member.name)
                count += int(member.isfile())
        command = [
            "tar",
            "--extract",
            "--xz",
            "--file",
            str(archive),
            "--directory",
            str(output),
            "--no-same-owner",
            "--no-same-permissions",
        ]
    else:
        raise ValueError("Unsupported archive format: " + kind)
    if not count:
        raise ValueError("Empty original archive")
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, XZ_DEFAULTS="-T4")
    print(f"Native extracting {archive.name}: {count} validated files", flush=True)
    subprocess.run(command, check=True, env=env)
    actual = sum(p.is_file() for p in output.rglob("*"))
    if actual != count:
        raise ValueError("Native extraction file count differs")
    return count


def stage_sources(raw_root, stage_root, archives, extract):
    raw_root, stage_root = Path(raw_root), Path(stage_root)
    stage_root.mkdir(parents=True, exist_ok=False)
    roots, evidence = {}, {}
    for family, entry in archives.items():
        source = raw_root / "archives" / entry["filename"]
        receipt = json.loads((raw_root / "receipts" / entry["receipt"]).read_text())
        if (
            receipt["sha256"] != entry["sha256"]
            or receipt["bytes"] != entry["bytes"]
            or not receipt["archive_complete"]
        ):
            raise ValueError("Independent archive receipt differs: " + family)
        destination = stage_root / entry["filename"]
        h, count, reported = hashlib.sha256(), 0, 0
        print(f"Staging {family}: {entry['bytes']} archive bytes from remote Volume", flush=True)
        with source.open("rb") as reader, destination.open("xb") as writer:
            for chunk in iter(lambda: reader.read(16 * 1024 * 1024), b""):
                writer.write(chunk)
                h.update(chunk)
                count += len(chunk)
                if count - reported >= 1024**3:
                    print(f"Staging {family}: {count}/{entry['bytes']} bytes", flush=True)
                    reported = count
        if count != entry["bytes"] or h.hexdigest() != entry["sha256"]:
            raise ValueError("Independent archive payload differs: " + family)
        output = stage_root / family
        files = extract(destination, output, entry["format"])
        if files != entry["files"]:
            raise ValueError("Original archive extraction count differs: " + family)
        roots[family] = str(output / entry["member_root"])
        evidence[family] = dict(archive_sha256=h.hexdigest(), archive_bytes=count, files=files)
        print(f"Staged {family}: {files} original files; source byte hash verified", flush=True)
    return roots, evidence


def stage_existing_sources(raw_root, stage_root, archives, workers=64):
    """Copy the independently extracted remote originals concurrently onto local SSD.

    Receipts pin archive lineage. The unchanged core subsequently hashes every
    staged image/label and requires the complete frozen inventory identity.
    """
    raw_root, stage_root = Path(raw_root), Path(stage_root)
    stage_root.mkdir(parents=True, exist_ok=False)
    source_roots = {
        "ccpd": raw_root / "ccpd2019/CCPD2019",
        "ccpd-green": raw_root / "ccpd2020/CCPD2020/ccpd_green",
        "crpd": raw_root / "crpd",
    }
    roots, evidence = {}, {}

    def copy_one(pair):
        source, destination = pair
        if source.is_symlink():
            raise ValueError("Symlink in original source: " + str(source))
        shutil.copyfile(source, destination)
        return destination.stat().st_size

    for family, entry in archives.items():
        receipt = json.loads((raw_root / "receipts" / entry["receipt"]).read_text())
        if (
            receipt["sha256"] != entry["sha256"]
            or receipt["bytes"] != entry["bytes"]
            or not receipt["archive_complete"]
            or not receipt["extracted"]
        ):
            raise ValueError("Independent extraction receipt differs: " + family)
        source, destination = source_roots[family], stage_root / family
        if not source.is_dir() or source.is_symlink():
            raise ValueError("Missing or symlinked original root: " + str(source))
        files = []
        for directory, subdirs, names in os.walk(source, followlinks=False):
            directory = Path(directory)
            if any((directory / name).is_symlink() for name in subdirs):
                raise ValueError("Symlink directory in original source")
            target = destination / directory.relative_to(source)
            target.mkdir(parents=True, exist_ok=True)
            for name in sorted(names):
                if directory == source and name == ".ingestion-complete.json":
                    continue  # Service receipt, not a member of the author's archive.
                files.append((directory / name, target / name))
        if len(files) != entry["files"]:
            raise ValueError(f"Original extraction member count differs: {family}: {len(files)}")
        copied_bytes, completed = 0, 0
        print(f"Parallel staging {family}: {len(files)} original files", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(files), 1024):
                copied_bytes += sum(pool.map(copy_one, files[start : start + 1024]))
                completed = min(start + 1024, len(files))
                if completed % 10240 == 0 or completed == len(files):
                    print(f"Parallel staged {family}: {completed}/{len(files)} files", flush=True)
        roots[family] = str(destination)
        evidence[family] = dict(
            method="parallel-byte-copy-of-independent-remote-extraction",
            archive_sha256=entry["sha256"],
            files=completed,
            uncompressed_bytes=copied_bytes,
            source_validation="Full staged image/label SHA256 inventory checked by frozen core",
        )
    return roots, evidence


def extraction_helper(project):
    if all(shutil.which(name) for name in ("tar", "xz", "unzip")):
        return native_extract
    path = Path(project) / "scripts/cloud/raw_ingest.py"
    spec = importlib.util.spec_from_file_location("frozen_raw_ingest", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result.extract_archive
