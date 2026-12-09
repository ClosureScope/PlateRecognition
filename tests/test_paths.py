"""Only three explicit raw roots and one workspace are needed on a new machine."""

import ast
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from plate_recognition import paths


def deployment(tmp_path):
    return dict(
        datasets={
            "ccpd": str(tmp_path / "disk-a/scenes"),
            "ccpd-green": str(tmp_path / "another/mount/green"),
            "crpd": str(tmp_path / "third-device/author-labels"),
        },
        workspace=str(tmp_path / "outputs"),
    )


def install_config(tmp_path, monkeypatch, config=None):
    value = deployment(tmp_path) if config is None else config
    file = tmp_path / "deployment.json"
    file.write_text(json.dumps(value))
    monkeypatch.setenv("PLATE_PATHS_CONFIG", str(file))
    return value, file


def test_only_explicit_roots_and_workspace_are_used(tmp_path, monkeypatch):
    config, _ = install_config(tmp_path, monkeypatch)
    monkeypatch.setenv("PLATE_DATA_ROOT", str(tmp_path / "not-an-input"))
    monkeypatch.chdir(tmp_path.parent)
    assert paths.dataset_roots() == {k: Path(v) for k, v in config["datasets"].items()}
    assert paths.workspace() == Path(config["workspace"])
    for name in paths.ARTIFACTS:
        assert paths.location(name).is_relative_to(paths.workspace())
    assert not paths.workspace().exists()  # Resolving paths does not require prepared data.


def test_relative_values_are_anchored_only_to_the_config_file(tmp_path, monkeypatch):
    config = deployment(tmp_path)
    config["datasets"]["ccpd"] = "relative/raw-author-data"
    config["workspace"] = "generated"
    install_config(tmp_path, monkeypatch, config)
    monkeypatch.chdir(tmp_path.parent)
    assert paths.dataset_roots()["ccpd"] == tmp_path / "relative/raw-author-data"
    assert paths.workspace() == tmp_path / "generated"


def test_explicit_config_selection_survives_changing_cwd(tmp_path, monkeypatch):
    config, file = install_config(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    paths.select_configuration(file.name)
    monkeypatch.chdir(tmp_path.parent)
    assert paths.dataset_roots()["crpd"] == Path(config["datasets"]["crpd"])


def test_move_code_raw_roots_and_workspace_without_rewriting_metadata(tmp_path, monkeypatch):
    config, file = install_config(tmp_path, monkeypatch)
    old = tmp_path / "first/code"
    moved = tmp_path / "second/submission"
    (old / "src").mkdir(parents=True)
    shutil.copyfile(paths.__file__, old / "src/paths.py")
    moved.parent.mkdir()
    old.rename(moved)
    spec = importlib.util.spec_from_file_location("relocated_paths", moved / "src/paths.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metadata = {
        "source": "dataset:ccpd/scene.jpg",
        "pool": "path:ocr_pool/images/a.png",
        "job": "path:jobs/ocr-svtr.json",
        "code": "project:configs/training.json",
    }
    original = module.transform(metadata, expand=True)
    config["datasets"]["ccpd"] = str(tmp_path / "arbitrary-source-device/photos")
    config["workspace"] = str(tmp_path / "unrelated-output-device/new-place")
    file.write_text(json.dumps(config))
    expanded = module.transform(metadata, expand=True)
    assert expanded["source"] == str(Path(config["datasets"]["ccpd"]) / "scene.jpg")
    assert expanded["pool"].startswith(config["workspace"])
    assert expanded["code"] == str(moved / "configs/training.json")
    assert expanded != original
    assert module.transform(expanded) == metadata


def test_unregistered_absolute_paths_are_not_guessed_as_siblings(tmp_path, monkeypatch):
    install_config(tmp_path, monkeypatch)
    outside = str(tmp_path / "explicit-cli-input/photo.jpg")
    assert paths.reference(outside) == outside
    assert "../" not in paths.reference(outside)


@pytest.mark.parametrize(
    "value",
    [
        "workspace:../escape",
        "dataset:ccpd/../escape",
        "path:ocr_pool/../escape",
        "split:../escape",
        "project:../escape",
    ],
)
def test_named_paths_reject_escape(tmp_path, monkeypatch, value):
    install_config(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="escapes"):
        paths.resolve(value)


def test_workspace_cannot_write_into_originals(tmp_path, monkeypatch):
    config = deployment(tmp_path)
    config["workspace"] = config["datasets"]["crpd"] + "/generated"
    install_config(tmp_path, monkeypatch, config)
    with pytest.raises(ValueError, match="inside original"):
        paths.workspace()


@pytest.mark.parametrize("change", ["missing_source", "old_locations", "empty", "alias"])
def test_missing_or_derived_input_configuration_is_rejected(tmp_path, monkeypatch, change):
    config = deployment(tmp_path)
    if change == "missing_source":
        del config["datasets"]["ccpd-green"]
    elif change == "old_locations":
        config["locations"] = {"crops": "/unknown"}
    elif change == "empty":
        config["workspace"] = ""
    else:
        config["workspace"] = "dataset:ccpd/generated"
    install_config(tmp_path, monkeypatch, config)
    with pytest.raises(ValueError):
        paths.configuration()


def test_data_preparation_passes_every_raw_and_output_path_explicitly(tmp_path, monkeypatch):
    from plate_recognition import data_cli

    config, _ = install_config(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(data_cli.subprocess, "run", lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr("sys.argv", ["data", "prepare"])
    data_cli.main()
    command = calls[0]
    for name, root in config["datasets"].items():
        assert command[command.index("--" + name) + 1] == root
    for flag in ("--split-dir", "--filter-dir", "--reference-output", "--verification-output"):
        assert Path(command[command.index(flag) + 1]).is_relative_to(paths.workspace())


def test_main_has_no_sibling_runtime_imports():
    for source in (paths.PROJECT / "src").rglob("*.py"):
        assert "feat-final" not in source.read_text(), source
        assert "feat-selftrained-modules" not in source.read_text(), source


@pytest.mark.parametrize(
    "script, action",
    [
        ("filter_raw_datasets.py", None),
        ("split_raw_datasets.py", "build"),
        ("split_raw_datasets.py", "verify"),
    ],
)
def test_direct_data_tools_use_the_same_four_paths(tmp_path, monkeypatch, script, action):
    config, _ = install_config(tmp_path, monkeypatch)
    source = paths.PROJECT / "scripts/data" / script
    spec = importlib.util.spec_from_file_location("configured_data_tool", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    monkeypatch.setattr(module.kernel, "main", lambda: calls.append(list(module.sys.argv)))
    argv = [script] + ([action] if action else [])
    option = "--expected-manifest-sha256" if action == "verify" else "--expected-inventory-sha256"
    monkeypatch.setattr("sys.argv", [*argv, option, "fixture"])
    monkeypatch.chdir(tmp_path.parent)
    module.main()
    command = calls[0]
    assert command[command.index(option) + 1] == "fixture"
    if action in (None, "verify"):
        for name, root in config["datasets"].items():
            assert command[command.index("--" + name) + 1] == root
    if action == "verify":
        assert command[command.index("--split-dir") + 1] == str(paths.split_directory())
    elif action == "build":
        assert command[command.index("--filter-dir") + 1] == str(paths.location("audit"))
        assert command[command.index("--output") + 1] == str(paths.split_directory())
    else:
        assert command[command.index("--output") + 1] == str(paths.location("audit"))


def test_owned_artifacts_have_business_consumers():
    used = {"split"}  # split_directory() is the named public accessor.
    for directory in ("src", "scripts"):
        for source in (paths.PROJECT / directory).rglob("*.py"):
            if source == Path(paths.__file__):
                continue
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, ast.Call) and node.args:
                    name = (
                        node.func.id
                        if isinstance(node.func, ast.Name)
                        else getattr(node.func, "attr", "")
                    )
                    if name in {"location", "target"} and isinstance(node.args[0], ast.Constant):
                        used.add(node.args[0].value)

    def refs(value):
        if isinstance(value, dict):
            for v in value.values():
                refs(v)
        elif isinstance(value, list):
            for v in value:
                refs(v)
        elif isinstance(value, str) and value.startswith("path:"):
            used.add(value[5:].split("/")[0])

    for source in (paths.PROJECT / "configs").rglob("*.json"):
        refs(json.loads(source.read_text()))
    assert used == set(paths.ARTIFACTS) | set(paths.RESULT_WEIGHTS)
    config = json.loads((paths.PROJECT / "configs/paths.json").read_text())
    assert set(config) == {"datasets", "workspace"}
    assert set(config["datasets"]) == set(paths.DATASETS)
