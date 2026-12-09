"""Official inference wrappers. Ground truth is never passed into these classes."""

import os
import subprocess

import cv2
import numpy as np


class Hyper:
    def __init__(self, path):
        from hyperlpr import CaptureDetector, bootstrap

        factory, self.identity = bootstrap(path, 2)
        self.engine = factory(folder=str(path), detect_level=1)
        self.observer = CaptureDetector(self.engine.pipeline.detector)
        self.engine.pipeline.detector = self.observer

    def scene(self, image):
        results = self.engine(image)
        raw = self.observer.outputs
        used, output = set(), []
        for text, confidence, kind, box in results:
            index = next(
                i for i, v in enumerate(raw) if i not in used and v[:4].astype(int).tolist() == box
            )
            used.add(index)
            output.append(
                dict(
                    text=text,
                    confidence=float(confidence),
                    plate_type=int(kind),
                    quad=raw[index][5:13].reshape(4, 2).tolist(),
                    score=float(raw[index][4]),
                )
            )
        return output


class Nvidia:
    def __init__(self, path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "nvidia-ch-lprnet.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.input = self.session.get_inputs()[0]
        self.labels = (path / "nvidia-dict-ch.txt").read_text().splitlines()
        self.identity = dict(
            input=self.input.name,
            shape=self.input.shape,
            outputs=[
                dict(name=o.name, shape=o.shape, type=o.type) for o in self.session.get_outputs()
            ],
            normalization="RGB float32 /255; direct resize 96x48; official DeepStream config",
        )

    def recognize(self, image):
        value = (
            cv2.cvtColor(cv2.resize(image, (96, 48)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        )
        value = np.transpose(value, (2, 0, 1))[None]
        outputs = self.session.run(None, {self.input.name: value})
        indices = next(v for v in outputs if np.issubdtype(v.dtype, np.integer)).reshape(-1)
        previous, result = None, []
        for index in indices.tolist():
            if index != previous and 0 <= index < len(self.labels):
                result.append(self.labels[index])
            previous = index
        return "".join(result) if len(result) >= 3 else ""


class Easy:
    def __init__(self, path):
        self.process = subprocess.Popen(
            [str((path / "baseline-easypr").resolve())],
            cwd=path / "EasyPR-master",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.identity = dict(
            runtime="OpenCV 4.6.0 system C++",
            defaults="Unmodified CPlateRecognize defaults, GUI output disabled",
        )

    def scene_path(self, path):
        import json

        self.process.stdin.write(str(path) + "\n")
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("EasyPR worker exited: " + str(self.process.poll()))
            if line.startswith("BASELINE_JSON "):
                result = json.loads(line[len("BASELINE_JSON ") :])
                if result.get("error"):
                    raise RuntimeError(result["error"])
                return result["predictions"]


def create(name, path):
    if name == "hyperlpr3":
        return Hyper(path / "hyperlpr3")
    if name == "ppvehicle":
        os.environ["BASELINE_PPVEHICLE_MODELS"] = str(path / "ppvehicle")
        from ppvehicle import PPVehicle

        class Paddle(PPVehicle):
            identity = {
                "pipeline": "release/2.8.1 official vehicle -> plate DB -> plate CRNN",
                "device": "GPU",
            }

            def scene(self, image):
                return super().scene(image)[1]

        return Paddle()
    return {"nvidia": Nvidia, "easypr": Easy}[name](path)
