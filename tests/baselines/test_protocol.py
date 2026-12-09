"""Every baseline pins only its official assets and refuses identity changes on resume."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ASSETS = {
    "hyperlpr3": ["hyperlpr3/det.onnx", "hyperlpr3/rec.onnx"],
    "ppvehicle": ["ppvehicle/vehicle/model.json", "ppvehicle/plate/model.pdiparams"],
    "easypr": ["EasyPR-master/model/svm.xml", "baseline-easypr"],
    "nvidia": ["nvidia-ch-lprnet.onnx", "nvidia-dict-ch.txt"],
}


@pytest.mark.parametrize("model", ASSETS)
def test_protocol_asset_scope_and_strict_resume(tmp_path, monkeypatch, model):
    support = ROOT / "scripts/evaluation/baseline_support"
    monkeypatch.syspath_prepend(str(support))
    spec = importlib.util.spec_from_file_location(
        "baseline_protocol_fixture", support / "protocol.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    project = tmp_path / "code"
    files = [
        "src/paths.py",
        "scripts/evaluation/baselines.py",
        "scripts/evaluation/setup_baselines.py",
        "configs/baselines.json",
        "configs/baseline-assets.json",
        "configs/baseline-ppvehicle-identity.json",
        "scripts/evaluation/baseline_support/helper.py",
        "scripts/evaluation/easypr/worker.cpp",
        *[
            f"environments/{env}/{name}"
            for env in ("baselines", "paddle-baseline")
            for name in ("pyproject.toml", "uv.lock")
        ],
    ]
    assets = tmp_path / "assets"
    for path in [
        *(project / name for name in files),
        *(assets / name for group in ASSETS.values() for name in group),
        assets / "hyperlpr3/source.zip",
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name)
    monkeypatch.setattr(module, "ROOT", project)
    registry = {model: {"type": "ocr" if model == "nvidia" else "system"}, "policy": "fixed"}
    protocol = module.build_protocol(model, {"state": "completed"}, registry, assets)
    assert set(protocol["asset_pins"]) == set(ASSETS[model])
    environment = "paddle-baseline" if model == "ppvehicle" else "baselines"
    assert set(protocol["environment_pins"]) == {
        f"environments/{environment}/pyproject.toml",
        f"environments/{environment}/uv.lock",
    }
    assert "scripts/evaluation/baselines.py" in protocol["pins"]
    folder = tmp_path / "results"
    module.freeze_protocol(folder, protocol)
    module.freeze_protocol(folder, protocol)
    with pytest.raises(AssertionError, match="Protocol changed"):
        module.freeze_protocol(folder, dict(protocol, policy="changed"))
    snapshot = folder / "source-snapshot/src/paths.py"
    snapshot.write_text("corrupt")
    with pytest.raises(AssertionError):
        module.freeze_protocol(folder, protocol)
