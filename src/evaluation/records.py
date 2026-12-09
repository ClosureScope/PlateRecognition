"""Load resumable self-trained records and authenticate them before inference."""

import json

from .scene import scene_truth


def load_completed(path, references):
    completed = {}
    if path.exists():
        with path.open("r+b") as stream:
            valid_end = 0
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    stream.truncate(valid_end)
                    break
                record = json.loads(line)
                if record["id"] in completed:
                    raise ValueError("Duplicate persisted scene ID")
                completed[record["id"]] = record
                valid_end = stream.tell()
    for scene_id, record in completed.items():
        row = references.get(scene_id)
        if row is None or record["input_sha256"] != row["sha256"]:
            raise ValueError("Persisted scene is not a member of this protocol")
        if record["truth"] != scene_truth(row):
            raise ValueError("Persisted scene truth differs from the frozen split")
    return completed
