"""Read-only indexed metadata avoids copying full releases into spawned loader workers."""

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from plate_recognition.paths import location

from .artifacts import sha
from .journal import atomic_json


class DiskRows(Sequence):
    @classmethod
    def from_jsonl(cls, path, checksum):
        """Index an authenticated source file without copying or decoding all rows."""
        import hashlib
        import uuid

        path = Path(path).resolve()
        directory = location("cache") / "source-indexes"
        directory.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(str(path).encode()).hexdigest() + "-" + checksum
        index = directory / (key + ".bin")
        offsets = []
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                digest.update(line)
                if line.strip():
                    offsets.append(offset)
        if digest.hexdigest() != checksum:
            raise ValueError("Indexed source records changed")
        expected = np.asarray(offsets, dtype=np.int64).tobytes()
        if not index.exists() or index.read_bytes() != expected:
            temporary = index.with_suffix(".partial-" + uuid.uuid4().hex)
            temporary.write_bytes(expected)
            temporary.replace(index)
        return cls(path, index, len(offsets))

    @classmethod
    def create(cls, rows, identity):
        import hashlib

        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        directory = location("cache") / key
        directory.mkdir(parents=True, exist_ok=True)
        data, index, manifest = [
            directory / name for name in ("rows.jsonl", "index.bin", "manifest.json")
        ]
        if manifest.exists():
            meta = json.loads(manifest.read_text())
            if (
                meta["identity"] != identity
                or sha(data) != meta["data_sha256"]
                or sha(index) != meta["index_sha256"]
            ):
                raise ValueError("Indexed training metadata changed")
            return cls(data, index, meta["count"])
        offsets = []
        temporary = directory / "rows.partial"
        with temporary.open("wb") as stream:
            for row in rows:
                offsets.append(stream.tell())
                stream.write(json.dumps(row, ensure_ascii=False).encode() + b"\n")
        temporary.replace(data)
        np.asarray(offsets, dtype=np.int64).tofile(directory / "index.partial")
        (directory / "index.partial").replace(index)
        atomic_json(
            manifest,
            dict(
                identity=identity,
                count=len(offsets),
                data_sha256=sha(data),
                index_sha256=sha(index),
            ),
        )
        return cls(data, index, len(offsets))

    def __init__(self, data, index, count):
        self.data, self.index, self.count = str(data), str(index), count
        self._offsets = self._fd = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.count))]
        index = int(index)
        if index < 0:
            index += self.count
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self._offsets is None:
            self._offsets = np.memmap(self.index, mode="r", dtype=np.int64, shape=(self.count,))
            self._fd = os.open(self.data, os.O_RDONLY)
        start = int(self._offsets[index])
        end = (
            int(self._offsets[index + 1]) if index + 1 < self.count else os.fstat(self._fd).st_size
        )
        return json.loads(os.pread(self._fd, end - start, start))

    def __iter__(self):
        with Path(self.data).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    def __getstate__(self):
        return {**self.__dict__, "_fd": None, "_offsets": None}

    def __del__(self):
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
