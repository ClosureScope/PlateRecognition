"""Explicit raw inputs and one owned workspace; never infer external directory relations."""

import json
import os
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
DATASETS = ("ccpd", "ccpd-green", "crpd")
# These are files/directories produced or downloaded by this application, not inputs
# the reproducer must locate. All belong to the explicitly configured workspace.
ARTIFACTS = {
    "audit": "reproduction/audit",
    "split": "reproduction/split",
    "prepared": "reproduction/prepared",
    "detector": "reproduction/prepared/detector",
    "crops": "reproduction/prepared/crops",
    "ocr_pool": "reproduction/prepared/ocr-pool",
    "jobs": "reproduction/prepared/jobs",
    "cohort": "reproduction/test/cohort",
    "gt_crops": "reproduction/test/gt-crops",
    "runs": "reproduction/runs",
    "cache": "reproduction/cache",
    "glyph_atlas": "assets/fonts/plate-atlas-df4757f9",
    "baseline_assets": "reproduction/assets/baselines",
    "generic_weights": "reproduction/assets/generic/yolo11s-pose.pt",
    "baseline_runs": "reproduction/runs/baselines",
}
RESULT_WEIGHTS = ("yolo_weights", "svtr_weights", "color_weights")


def _child(root, relative):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Path escapes configured root")
    return path


def configuration():
    path = Path(os.environ.get("PLATE_PATHS_CONFIG", PROJECT / "configs/paths.json")).expanduser()
    path = path.resolve()
    stat = path.stat()
    return _configuration(str(path), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=16)
def _configuration(filename, mtime, size):
    path = Path(filename)
    config = json.loads(path.read_text(encoding="utf-8"))
    if set(config) != {"datasets", "workspace"}:
        raise ValueError("paths.json requires only datasets and workspace")
    if not isinstance(config["datasets"], dict) or set(config["datasets"]) != set(DATASETS):
        raise ValueError("Configure each original dataset explicitly: ccpd, ccpd-green, crpd")

    def configured(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Configured paths must be nonempty strings")
        if value.startswith(("workspace:", "project:", "path:", "dataset:", "split:")):
            raise ValueError("paths.json entries must be literal filesystem paths")
        # Relative values have only one explicit anchor: this configuration file.
        result = Path(value).expanduser()
        return (result if result.is_absolute() else path.parent / result).resolve()

    roots = {name: configured(config["datasets"][name]) for name in DATASETS}
    work = configured(config["workspace"])
    if work.is_relative_to(PROJECT):
        raise ValueError("Workspace must be outside the submission package")
    for name, source in roots.items():
        if work.is_relative_to(source):
            raise ValueError("Workspace must not be inside original dataset: " + name)
        for relative in ("reproduction", "assets/fonts/plate-atlas-df4757f9"):
            generated = _child(work, relative)
            if source.is_relative_to(generated):
                raise ValueError("Original dataset overlaps generated artifacts: " + name)
    return dict(datasets={name: str(root) for name, root in roots.items()}, workspace=str(work))


def select_configuration(path):
    """Resolve an explicitly selected config before a CLI changes working directory."""
    os.environ["PLATE_PATHS_CONFIG"] = str(Path(path).expanduser().resolve())


def workspace():
    return Path(configuration()["workspace"])


def dataset_roots():
    return {name: Path(root) for name, root in configuration()["datasets"].items()}


def location(name):
    if name in ARTIFACTS:
        return _child(workspace(), ARTIFACTS[name])
    if name in RESULT_WEIGHTS:
        # These assets are delivered with the package and declared by its manifest.
        assets = json.loads((PROJECT / "configs/assets.json").read_text())
        return _child(PROJECT, assets[name.removesuffix("_weights")]["path"])
    raise ValueError("Unknown application artifact: " + name)


def split_directory():
    return location("split")


def resolve(value):
    value = str(value)
    if value.startswith("workspace:"):
        return _child(workspace(), value[10:])
    if value.startswith("split:"):
        return _child(split_directory(), value[6:])
    if value.startswith("project:"):
        return _child(PROJECT, value[8:])
    if value.startswith(("path:", "dataset:")):
        kind, tail = value.split(":", 1)
        name, _, relative = tail.partition("/")
        if kind == "dataset":
            roots = dataset_roots()
            if name not in roots:
                raise ValueError("Unknown dataset: " + name)
            root = roots[name]
        else:
            root = location(name)
        return _child(root, relative)
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT / path).resolve()


def reference(value):
    path = Path(value)
    if not path.is_absolute():
        return str(value)
    path = path.resolve()
    candidates = _reference_roots(json.dumps(configuration(), sort_keys=True))
    for root, prefix in candidates:
        if path.is_relative_to(root):
            return prefix + ("" if path == root else path.relative_to(root).as_posix())
    # An explicit CLI path outside declared roots stays absolute. Never guess a
    # sibling layout or manufacture project:../../ references for unknown inputs.
    return str(path)


@lru_cache(maxsize=16)
def _reference_roots(identity):
    candidates = [(workspace(), "workspace:"), (PROJECT, "project:")]
    candidates += [(root, "dataset:" + name + "/") for name, root in dataset_roots().items()]
    candidates += [(location(name), "path:" + name + "/") for name in ARTIFACTS]
    candidates.append((split_directory(), "split:"))
    # Stable tie-breaking keeps split: as the canonical split reference.
    return sorted(
        candidates, key=lambda item: (len(item[0].parts), item[1] == "split:"), reverse=True
    )


def transform(value, expand=False):
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, dict):
        return {transform(k, expand): transform(v, expand) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [transform(v, expand) for v in value]
    if isinstance(value, str):
        if expand:
            return (
                str(resolve(value))
                if value.startswith(("workspace:", "project:", "path:", "dataset:", "split:"))
                else value
            )
        return reference(value) if Path(value).is_absolute() else value
    return value


def read_json(path):
    return transform(json.loads(resolve(path).read_text()), expand=True)
