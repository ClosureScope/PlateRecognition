"""Freeze baseline source, model and environment identities separately from inference."""

import shutil
import sys

from common import ROOT, read, sha, write


def build_protocol(model, verification, registry, assets):
    pins = {
        str(p.relative_to(ROOT)): sha(p)
        for p in [
            ROOT / "src/paths.py",
            ROOT / "scripts/evaluation/baselines.py",
            ROOT / "scripts/evaluation" / "setup_baselines.py",
            ROOT / "configs/baselines.json",
            ROOT / "configs/baseline-assets.json",
            ROOT / "configs/baseline-ppvehicle-identity.json",
            *sorted((ROOT / "scripts/evaluation" / "baseline_support").glob("*.py")),
            *sorted((ROOT / "scripts/evaluation" / "easypr").glob("*")),
        ]
    }
    relevant = {
        "hyperlpr3": [assets / "hyperlpr3"],
        "ppvehicle": [assets / "ppvehicle"],
        "easypr": [assets / "EasyPR-master/model", assets / "baseline-easypr"],
        "nvidia": [assets / "nvidia-ch-lprnet.onnx", assets / "nvidia-dict-ch.txt"],
    }[model]
    files = []
    for p in relevant:
        if p.is_dir():
            files.extend(q for q in p.rglob("*") if q.is_file())
        else:
            files.append(p)
    asset_pins = {
        str(p.relative_to(assets)): sha(p) for p in sorted(files) if p.suffix not in [".gz", ".zip"]
    }
    env = ROOT / "environments" / ("paddle-baseline" if model == "ppvehicle" else "baselines")
    env_pins = {
        str(p.relative_to(ROOT)): sha(p)
        for p in [env / "pyproject.toml", env / "uv.lock"]
        if p.exists()
    }
    return dict(
        schema="official-baseline-test-v1",
        model=model,
        split="test",
        verification=verification,
        spec=registry[model],
        pins=pins,
        asset_pins=asset_pins,
        environment_pins=env_pins,
        python=sys.executable,
        policy=registry["policy"],
    )


def freeze_protocol(folder, protocol):
    protocol_path = folder / "protocol.json"
    if protocol_path.exists():
        assert read(protocol_path) == protocol, "Protocol changed; use a new output directory"
    else:
        write(protocol_path, protocol)
    snapshot = folder / "source-snapshot"
    for relative in protocol["pins"]:
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copyfile(ROOT / relative, destination)
        assert sha(destination) == protocol["pins"][relative]
