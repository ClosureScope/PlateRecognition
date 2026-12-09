"""Interrupted logs may lose a tail; complete records must retain frozen identity."""

import json

import pytest

from plate_recognition.evaluation.records import load_completed
from plate_recognition.evaluation.scene import scene_truth


def fixture_rows():
    row = dict(
        id="scene",
        sha256="source-hash",
        plates=[dict(text="京 A·12345", color="blue", quad=[[0, 0], [9, 0], [9, 4], [0, 4]])],
    )
    record = dict(id=row["id"], input_sha256=row["sha256"], truth=scene_truth(row))
    return row, record


def test_resume_keeps_complete_prefix_and_removes_only_partial_tail(tmp_path):
    row, record = fixture_rows()
    path = tmp_path / "records.jsonl"
    complete = (json.dumps(record) + "\n").encode()
    path.write_bytes(complete + b'{"id":')
    assert load_completed(path, {row["id"]: row}) == {row["id"]: record}
    assert path.read_bytes() == complete


@pytest.mark.parametrize("change", ["duplicate", "foreign", "hash", "truth", "corruption"])
def test_resume_rejects_invalid_complete_records(tmp_path, change):
    row, record = fixture_rows()
    if change == "foreign":
        record["id"] = "other-scene"
    elif change == "hash":
        record["input_sha256"] = "changed"
    elif change == "truth":
        record["truth"][0]["text"] = "changed"
    content = json.dumps(record) + "\n"
    if change == "duplicate":
        content += content
    elif change == "corruption":
        content += "invalid complete JSON\n"
    path = tmp_path / "records.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_completed(path, {row["id"]: row})
    assert path.read_text() == content


@pytest.mark.parametrize("changed", ["source", "metrics"])
def test_published_result_rejects_source_or_metric_changes(tmp_path, changed):
    from plate_recognition.evaluation.current import sha, source_identity, validate_current

    def write(relative, value):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return path

    # Mechanical publication fixture: no measured model scores are invented.
    for relative in (
        "src/inference.py",
        "src/predict.py",
        "src/paths.py",
        "configs/assets.json",
        "configs/detector-input-policy.json",
        "configs/ocr-input-policy.json",
    ):
        write(relative, {})
    source = tmp_path / "src/inference.py"
    source.write_text("# deployment changes\n")
    metrics = write(
        "docs/metrics/test_metrics.json",
        dict(
            version="fixture",
            state="completed",
            records_sha256="fixture-records",
            protocol_sha256="fixture-protocol",
            current_source_sha256=source_identity(tmp_path),
        ),
    )
    write(
        "configs/evaluation/latest.json",
        dict(
            state="current",
            version="fixture",
            metrics="docs/metrics/test_metrics.json",
            metrics_sha256=sha(metrics),
        ),
    )
    assert validate_current(tmp_path)["version"] == "fixture"
    path = {"source": source, "metrics": metrics}[changed]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError):
        validate_current(tmp_path)
