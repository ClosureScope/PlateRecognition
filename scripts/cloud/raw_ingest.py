"""Raw archive ingestion helpers; no image decoding, filtering or split generation."""

import hashlib
import json
import shutil
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def download_drive(file_id, destination):
    """Use Drive's explicit export endpoint; gdown 5.2 resets this query away."""
    import requests
    from gdown.download import get_url_from_gdrive_confirmation

    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    destination = Path(destination)
    start = destination.stat().st_size if destination.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    try:
        with requests.Session() as session:
            for _ in range(4):
                with session.get(url, stream=True, timeout=(30, 120), headers=headers) as response:
                    response.raise_for_status()
                    if not response.headers.get("Content-Disposition"):
                        page = response.raw.read(256 * 1024).decode("utf-8", errors="replace")
                        url = get_url_from_gdrive_confirmation(page)
                        parsed = urlsplit(url)
                        if parsed.scheme != "https" or not (
                            (parsed.hostname or "").endswith(".google.com")
                            or (parsed.hostname or "").endswith(".googleusercontent.com")
                        ):
                            raise ValueError("Unexpected Drive confirmation host")
                        continue
                    append = start > 0 and response.status_code == 206
                    if response.status_code == 206 and not response.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {start}-"):
                        raise ValueError("Download resume Content-Range mismatch")
                    completed = start if append else 0
                    length = response.headers.get("Content-Length")
                    expected = completed + int(length) if length is not None else None
                    print(
                        f"Downloading {destination.name}: resume={completed}, total={expected}",
                        flush=True,
                    )
                    reported = completed
                    with destination.open("ab" if append else "wb") as output:
                        for chunk in response.iter_content(8 * 1024 * 1024):
                            output.write(chunk)
                            completed += len(chunk)
                            if completed - reported >= 256 * 1024 * 1024:
                                print(
                                    f"{destination.name}: {completed}/{expected} bytes", flush=True
                                )
                                reported = completed
                    if expected is not None and completed != expected:
                        raise OSError(f"Truncated download: {completed}/{expected}")
                    return
            raise ValueError("Drive confirmation did not produce an archive")
    except requests.RequestException as exc:
        raise OSError(f"Drive network failure: {type(exc).__name__}") from exc


def extract_archive(archive, destination, kind):
    """Reject links and escaping paths; retain original file contents and names."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if kind == "zip":
        count = 0
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination):
                    raise ValueError(f"Escaping ZIP path: {member.filename}")
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"ZIP symlink: {member.filename}")
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(member) as incoming, target.open("xb") as outgoing:
                        shutil.copyfileobj(incoming, outgoing, 8 * 1024 * 1024)
                    count += 1
    elif kind == "tar":
        count = 0
        with tarfile.open(archive, "r|*") as source:
            for member in source:
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsupported TAR member: {member.name}")
                if not (destination / member.name).resolve().is_relative_to(destination):
                    raise ValueError(f"Escaping TAR path: {member.name}")
                source.extract(member, destination, filter="data")
                count += int(member.isfile())
    else:
        raise ValueError(f"Unsupported archive format: {kind}")
    if not count:
        raise ValueError("Archive contains no files")
    return count


def ingest(name, spec, root, commit, extract=True):
    """Commit archive before extraction so extraction can retry without downloading."""
    root = Path(root)
    archives = root / "archives"
    receipts = root / "receipts"
    archives.mkdir(parents=True, exist_ok=True)
    receipts.mkdir(parents=True, exist_ok=True)
    archive = archives / spec["filename"]
    receipt_path = receipts / f"{name}.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    if receipt and receipt["spec"] != spec:
        raise ValueError("Source changed; use a new Volume instead of overwriting raw data")
    if receipt:
        print(f"Checking persisted archive: {archive}", flush=True)
        if not archive.is_file() or sha256(archive) != receipt["sha256"]:
            raise ValueError("Persisted archive missing or checksum mismatch")
    else:
        if archive.exists():
            raise ValueError(f"Untracked archive exists; inspect before retrying: {archive}")
        with tempfile.TemporaryDirectory(prefix=f"{name}-") as scratch:
            downloaded = Path(scratch) / spec["filename"]
            uploaded = root / "inbox" / spec["filename"]
            if uploaded.is_file():
                print(f"Using uploaded original archive: {uploaded}", flush=True)
                shutil.copyfile(uploaded, downloaded)
            else:
                for attempt in range(3):
                    try:
                        download_drive(spec["file_id"], downloaded)
                        break
                    except (OSError, ValueError) as exc:
                        print(f"{name} download attempt {attempt + 1} failed: {exc}", flush=True)
                        if attempt == 2:
                            raise
                        time.sleep(10 * (attempt + 1))
            # Reject HTML quota/login pages and incorrect archive types before persistence.
            valid = (
                zipfile.is_zipfile(downloaded)
                if spec["format"] == "zip"
                else (tarfile.is_tarfile(downloaded))
            )
            if not valid:
                raise ValueError("Download is not the expected archive (Drive quota/login?)")
            receipt = dict(
                dataset=name,
                spec=spec,
                sha256=sha256(downloaded),
                bytes=downloaded.stat().st_size,
                archive_complete=True,
                extracted=False,
                acquisition="uploaded-original" if uploaded.is_file() else "official-drive",
            )
            partial = archive.with_suffix(archive.suffix + ".partial")
            shutil.copyfile(downloaded, partial)
            if sha256(partial) != receipt["sha256"]:
                raise ValueError("Archive copy checksum mismatch")
            partial.replace(archive)
            write_json(receipt_path, receipt)
            commit()
    if extract and not receipt["extracted"]:
        destination = root / name
        if destination.exists():
            marker = destination / ".ingestion-complete.json"
            completed = json.loads(marker.read_text()) if marker.is_file() else {}
            if completed.get("sha256") != receipt["sha256"]:
                raise ValueError(f"Untracked extracted directory: {destination}")
            receipt.update(extracted=True, files=completed["files"], directory=str(destination))
            write_json(receipt_path, receipt)
            commit()
            return receipt
        staging = root / f".{name}-extracting"
        if staging.exists():
            # Only remove this script's incomplete staging output, never published raw data.
            shutil.rmtree(staging)
        print(f"Extracting {archive} into {staging}", flush=True)
        receipt["files"] = extract_archive(archive, staging, spec["format"])
        (staging / ".ingestion-complete.json").write_text(json.dumps(receipt))
        staging.replace(destination)
        receipt["extracted"] = True
        receipt["directory"] = str(destination)
        write_json(receipt_path, receipt)
        commit()
    elif extract:
        if not (root / name / ".ingestion-complete.json").is_file():
            raise ValueError("Extraction completion marker missing")
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt
