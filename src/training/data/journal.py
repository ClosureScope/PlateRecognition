"""Append journals recover only a torn final line; committed entries are never skipped."""

import json
import os
import uuid
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def recover_lines(path):
    path = Path(path)
    if not path.exists():
        return
    with path.open("rb+") as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # Retain the torn bytes as evidence before truncating the tail.
                evidence = path.parent.parent / "recovery-evidence"
                evidence.mkdir(parents=True, exist_ok=True)
                (evidence / (path.parent.name + "-" + uuid.uuid4().hex + ".torn")).write_bytes(line)
                stream.truncate(position)
                break
            yield json.loads(line)
