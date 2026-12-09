"""Baseline cohort lookup follows configured sources, not archived host paths."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_cohort_joins_frozen_ids_under_independent_roots(tmp_path, monkeypatch):
    support = ROOT / "scripts/evaluation/baseline_support"
    monkeypatch.syspath_prepend(str(support))
    spec = importlib.util.spec_from_file_location(
        "configured_baselines", ROOT / "scripts/evaluation/baselines.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    configuration = tmp_path / "deployment.json"
    configuration.write_text(
        json.dumps(
            dict(
                datasets={
                    "ccpd": str(tmp_path / "photos-on-another-disk"),
                    "ccpd-green": str(tmp_path / "separate-green"),
                    "crpd": str(tmp_path / "third-source"),
                },
                workspace=str(tmp_path / "generated"),
            )
        )
    )
    monkeypatch.setenv("PLATE_PATHS_CONFIG", str(configuration))
    sources = [dict(id=str(i), dataset="ccpd", path=f"subset/{i}.jpg") for i in range(39128)]
    archived = [
        dict(
            id=str(i),
            path="/removed-developer-root/old-scene.jpg",
            truth=[
                dict(crop_path=f"/removed-crops/{i}-{j}.png") for j in range(2 if i < 566 else 1)
            ],
        )
        for i in range(39128)
    ]

    def rows(path):
        if path == module.paths.split_directory() / "test.jsonl":
            return iter(sources)
        assert path == module.paths.location("cohort") / "cohort.jsonl"
        return iter(archived)

    monkeypatch.setattr(module, "rows", rows)
    monkeypatch.chdir(tmp_path)
    values = module.cohort()
    assert values[0]["path"] == str(tmp_path / "photos-on-another-disk/subset/0.jpg")
    assert values[-1]["path"] == str(tmp_path / "photos-on-another-disk/subset/39127.jpg")
    assert values[0]["truth"][0]["crop_path"] == str(module.paths.location("gt_crops") / "0-0.png")
    assert not any("removed-" in row["path"] for row in values)
