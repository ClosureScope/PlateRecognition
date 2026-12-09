"""External glyph downloads keep pinned bytes and reject corrupt or changed assets."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "glyph_setup", ROOT / "scripts/data/setup_glyph_atlas.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    config = tmp_path / "code/configs"
    config.mkdir(parents=True)
    payloads = {"LICENSE": b"fixture license", "font_model/140_A.jpg": b"fixture glyph bytes"}
    data = {
        "repository": "https://github.com/example/glyphs",
        "git_tree_sha1": "fixed-commit",
        "files": [
            {"path": name, "sha256": hashlib.sha256(payload).hexdigest()}
            for name, payload in payloads.items()
        ],
    }
    manifest = config / "glyph-atlas.json"
    manifest.write_text(json.dumps(data) + "\n")
    policy = {
        "fonts": {"selected_atlas": {"sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}}
    }
    (config / "ocr-synthetic.json").write_text(json.dumps(policy))
    monkeypatch.setattr(module, "ROOT", config.parent)
    return manifest, tmp_path / "external-data/glyphs", payloads


def test_explicit_download_and_offline_verification(deployment):
    manifest, target, payloads = deployment
    urls = []

    def fetch(url):
        prefix = "https://raw.githubusercontent.com/example/glyphs/fixed-commit/"
        assert url.startswith(prefix)
        urls.append(url)
        return io.BytesIO(payloads[url.removeprefix(prefix)])

    with pytest.raises(FileNotFoundError):
        module.provision(manifest, target)
    assert not target.exists()
    result = module.provision(manifest, target, download=True, fetch=fetch)
    assert result["downloaded"] == 3 and len(urls) == 2
    assert (target / "atlas-index.json").read_bytes() == manifest.read_bytes()
    assert module.provision(manifest, target)["downloaded"] == 0


def test_bad_download_does_not_publish_partial_assets(deployment):
    manifest, target, payloads = deployment
    with pytest.raises(ValueError, match="Downloaded glyph SHA256"):
        module.provision(manifest, target, download=True, fetch=lambda url: io.BytesIO(b"bad"))
    assert not target.exists()


def test_existing_asset_is_never_overwritten(deployment):
    manifest, target, payloads = deployment
    target.mkdir(parents=True)
    (target / "LICENSE").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Existing glyph SHA256"):
        module.provision(manifest, target, download=True)
    assert (target / "LICENSE").read_bytes() == b"changed"
