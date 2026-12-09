"""Final native SVTR dataset checks, image reads, collators and padding batches."""

import hashlib
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Sampler

from plate_recognition.recognition.sequence.inputs import collate_native

from .batching import shape_batches


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Release paths must stay within their own root")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Release path escapes its own root")
    return path


class SyntheticRelease:
    def validate_record(self, row):
        for key in ["id", "path", "sha256", "group_id", "crop_dimensions"]:
            if not row.get(key):
                raise ValueError("Missing required release field: " + key)
        if row.get("synthetic") is not True or row.get("task") != self.task:
            raise ValueError("Only explicitly synthetic records of this task are accepted")
        if len(row["crop_dimensions"]) != 2 or min(row["crop_dimensions"]) < 1:
            raise ValueError("Invalid native crop dimensions")
        safe_path(self.root, row["path"])
        if row.get("sample_unit") != "text_line" or row.get("layout", "single") not in (
            "single",
            None,
        ):
            raise ValueError("Only single-row text lines are supported")
        text = row.get("text", "")
        if not 2 <= len(text) <= 8 or text != row.get("row_text"):
            raise ValueError("OCR label must be its own2..8character row_text")
        if set(text) - set(self.vocabulary):
            raise ValueError("Unsupported OCR symbol, including I/O")
        for key in ["parent_plate_id", "parent_layout", "plate_text", "row_box_in_parent"]:
            if row.get(key) is None:
                raise ValueError("Missing line lineage: " + key)
        count, index = row.get("row_count"), row.get("row_index")
        if type(count) is not int or count != 1 or type(index) is not int or not 0 <= index < count:
            raise ValueError("Invalid row index/count")
        expected = {"single"}
        if row["parent_layout"] not in expected:
            raise ValueError("Parent layout contradicts row_count")
        texts = row.get("parent_row_texts")
        if (
            not isinstance(texts, list)
            or len(texts) != count
            or not all(isinstance(t, str) and t for t in texts)
            or "".join(texts) != row["plate_text"]
            or texts[index] != text
        ):
            raise ValueError("Ordered row transcripts must reconstruct parent plate text")
        x0, y0, x1, y1 = row["row_box_in_parent"]
        if (
            any(type(v) is not int for v in [x0, y0, x1, y1])
            or min(x0, y0) < 0
            or x1 <= x0
            or y1 <= y0
            or [x1 - x0, y1 - y0] != row["crop_dimensions"]
        ):
            raise ValueError("Row box and native image dimensions disagree")

    def read_rgb(self, row):
        path = safe_path(self.root, row["path"])
        if sha(path) != row["sha256"]:
            raise ValueError("Generated image hash mismatch")
        with Image.open(path) as source:
            if source.mode != "RGB" or list(source.size) != row["crop_dimensions"]:
                raise ValueError("Expected unchanged nativeRGB pixels/dimensions")
            return source.copy()


class LineCollator:
    def __init__(self, vocabulary):
        self.index = {char: i + 1 for i, char in enumerate(vocabulary)}

    def __call__(self, items):
        tensors = []
        for rgb, row in items:
            values = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float() / 127.5 - 1
            target = torch.tensor([self.index[c] for c in row["text"]], dtype=torch.long)
            tensors.append((values, target, row))
        return collate_native(tensors)


class PaddingBatches(Sampler):
    """Every selected record once per epoch, deterministic small padding buckets."""

    def __init__(self, dataset, batch_size, seed):
        self.dataset, self.batch_size, self.seed = dataset, batch_size, seed
        self.epoch = 0
        self._cached_epoch, self._cached_batches = None, None

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self._cached_epoch == self.epoch:
            yield from self._cached_batches
            return
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.dataset)))
        rng.shuffle(order)
        self._cached_batches = shape_batches(
            order, self.dataset.rows, self.dataset.task, self.batch_size, rng
        )
        self._cached_epoch = self.epoch
        yield from self._cached_batches
