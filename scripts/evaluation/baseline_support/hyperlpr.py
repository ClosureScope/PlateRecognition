"""Local-cache bootstrap and detector observer for unmodified HyperLPR3 inference."""

import importlib
import importlib.metadata
import sys
import types

from common import sha


class CaptureDetector:
    """Observe the package detector output without changing the returned array."""

    def __init__(self, detector):
        self.detector, self.outputs = detector, []

    def __call__(self, image):
        outputs = self.detector(image)
        self.outputs = outputs.copy()
        return outputs


def bootstrap(model_root, threads):
    """Redirect only automatic asset initialization; retain package inference code intact."""
    distribution = importlib.metadata.distribution("hyperlpr3")
    package_root = distribution.locate_file("hyperlpr3")
    package = types.ModuleType("hyperlpr3")
    package.__path__ = [str(package_root)]
    sys.modules["hyperlpr3"] = package
    settings = importlib.import_module("hyperlpr3.config.settings")
    settings._DEFAULT_FOLDER_ = str(model_root.resolve())
    # The official import sees an already provisioned version folder, without HOME writes
    # or an automatic HTTP model download. Inference constructors and algorithms are stock.
    module = importlib.import_module("hyperlpr3.hyperlpr3")
    import onnxruntime as ort

    original = ort.InferenceSession

    def bounded_session(path, sess_options=None, *args, **kwargs):
        if sess_options is None:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = threads
            sess_options.inter_op_num_threads = 1
        return original(path, sess_options, *args, **kwargs)

    ort.InferenceSession = bounded_session
    provenance = {
        "package": "hyperlpr3",
        "version": distribution.version,
        "python_files": {
            str(p.relative_to(package_root)): sha(p) for p in package_root.rglob("*.py")
        },
        "onnxruntime": ort.__version__,
        "providers": ["CPUExecutionProvider"],
        "intra_op_threads": threads,
        "inter_op_threads": 1,
        "changes": (
            "Local model-cache bootstrap and session thread limits only; "
            "no inference/pre/postprocessing/threshold edits"
        ),
    }
    return module.LicensePlateCatcher, provenance
