import json
import sys
import types
from pathlib import Path

import pytest

package = types.ModuleType("plate_recognition")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "src")]
sys.modules["plate_recognition"] = package


@pytest.fixture
def glyph_atlas():
    from plate_recognition.paths import location

    atlas = location("glyph_atlas")
    if not (atlas / "atlas-index.json").is_file():
        pytest.skip("External glyph atlas missing (see docs/REPRODUCIBILITY.md)")
    return atlas


@pytest.fixture
def result_weights():
    from plate_recognition.paths import PROJECT

    assets = json.loads((PROJECT / "configs/assets.json").read_text())
    weights = {name: PROJECT / assets[name]["path"] for name in ("yolo", "svtr", "color")}
    if not all(path.is_file() for path in weights.values()):
        pytest.skip("External result weights missing (see docs/RELEASES.md)")
    return weights
