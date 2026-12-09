"""PP-Vehicle image pipeline with vehicle gating and source-coordinate plate outputs.

Class/function AST bodies are compiled unchanged from pinned official source. Only
unrelated CLI, keypoint augmentation and full vehicle-tracking imports are omitted.
Every plate is returned; GT never supplies a vehicle region or selects predictions.
The predictor loads the original two-file legacy model under Paddle3; weights and
exported preprocessing, output/NMS and official crop functions remain unchanged.
"""

import ast
import math
import os
import runpy
import time
from pathlib import Path
from types import SimpleNamespace

from common import ROOT, read, sha

MODEL_ROOT = Path(
    os.environ.get("BASELINE_PPVEHICLE_MODELS", ROOT / "models/weights/comparisons/ppvehicle")
)


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    assert {node.name for node in selected} == set(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)


class PPVehicle:
    def __init__(self):
        import cv2
        import numpy as np
        import paddle
        import yaml

        # Official 2022 postprocessor uses the removed NumPy alias, which was int.
        np.__dict__.setdefault("int", int)
        source = MODEL_ROOT / "source"
        for entry in read(source / "sources.json"):
            assert sha(source / entry["path"]) == entry["sha256"]
        for name, entry in read(MODEL_ROOT / "models.json").items():
            for relative, digest in entry["files"].items():
                assert sha(MODEL_ROOT / name / relative) == digest
        base = source / "deploy/pipeline/ppvehicle"
        namespace = dict(cv2=cv2, np=np, math=math, time=time)
        definitions(
            source / "deploy/python/preprocess.py",
            [
                "decode_image",
                "preprocess",
                "Resize_Mult32",
                "NormalizeImage",
                "Permute",
                "Resize",
                "PadStride",
            ],
            namespace,
        )
        utils = runpy.run_path(str(base / "vehicle_plateutils.py"))
        namespace.update({key: utils[key] for key in ["create_predictor", "get_rotate_crop_image"]})
        post = runpy.run_path(str(base / "vehicleplate_postprocess.py"))
        namespace["build_post_process"] = post["build_post_process"]
        definitions(base / "vehicle_plate.py", ["PlateDetector", "TextRecognizer"], namespace)
        paddle.enable_static()
        args = SimpleNamespace(device="GPU", run_mode="paddle", enable_mkldnn=False, cpu_threads=4)
        pipeline_config = yaml.safe_load(
            (source / "deploy/pipeline/config/infer_cfg_ppvehicle.yml").read_text()
        )
        self.config = dict(pipeline_config["VEHICLE_PLATE"])
        self.config.update(
            det_model_dir=str(MODEL_ROOT / "ch_PP-OCRv3_det_infer"),
            rec_model_dir=str(MODEL_ROOT / "ch_PP-OCRv3_rec_infer"),
            word_dict_path=str(base / "rec_word_dict.txt"),
        )
        self.detector = namespace["PlateDetector"](args, self.config)
        # Observe the original DB scores before its __call__ discards them.
        original_boxes = self.detector.postprocess_op.boxes_from_bitmap
        self.db_boxes = []

        def observe_boxes(*args, **kwargs):
            boxes, scores = original_boxes(*args, **kwargs)
            self.db_boxes.append((boxes.copy(), list(scores)))
            return boxes, scores

        self.detector.postprocess_op.boxes_from_bitmap = observe_boxes
        self.recognizer = namespace["TextRecognizer"](args, self.config)
        self.crop = namespace["get_rotate_crop_image"]
        definitions(source / "deploy/python/infer.py", ["create_inputs"], namespace)
        definitions(source / "deploy/python/keypoint_preprocess.py", ["expand_crop"], namespace)
        self.expand_crop = namespace["expand_crop"]
        self.preprocess = namespace["preprocess"]
        self.create_inputs = namespace["create_inputs"]
        self.namespace = namespace
        vehicle_root = MODEL_ROOT / "mot_ppyoloe_l_36e_ppvehicle"
        self.vehicle_config = yaml.safe_load((vehicle_root / "infer_cfg.yml").read_text())
        identity = read(MODEL_ROOT / "vehicle-model.json")
        for relative, digest in identity["files"].items():
            assert sha(vehicle_root / relative) == digest
        self.vehicle_ops = []
        for entry in self.vehicle_config["Preprocess"]:
            options = dict(entry)
            name = options.pop("type")
            self.vehicle_ops.append(namespace[name](**options))
        config = paddle.inference.Config(
            str(vehicle_root / "model.pdmodel"), str(vehicle_root / "model.pdiparams")
        )
        config.enable_use_gpu(200, 0)
        config.switch_ir_optim(True)
        config.enable_memory_optim()
        config.disable_glog_info()
        config.switch_use_feed_fetch_ops(False)
        self.vehicle_predictor = paddle.inference.create_predictor(config)
        self.vehicle_threshold = float(pipeline_config["crop_thresh"])

    def recognize(self, bgr):
        import cv2

        # The official image pipeline decodes RGB before all vehicle/plate stages.
        return self._recognize_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _recognize_rgb(self, rgb):
        results, _ = self.recognizer.predict_text([rgb])
        text, confidence = results[0]
        return dict(
            text=text,
            confidence=float(confidence),
            color="unknown",
            dimensions=[rgb.shape[1], rgb.shape[0]],
        )

    def scene(self, bgr):
        import cv2
        import numpy as np

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image, info = self.preprocess(rgb, self.vehicle_ops)
        inputs = self.create_inputs([image], [info])
        for name in self.vehicle_predictor.get_input_names():
            self.vehicle_predictor.get_input_handle(name).copy_from_cpu(inputs[name])
        self.vehicle_predictor.run()
        names = self.vehicle_predictor.get_output_names()
        vehicles = self.vehicle_predictor.get_output_handle(names[0]).copy_to_cpu()
        count = self.vehicle_predictor.get_output_handle(names[1]).copy_to_cpu()
        assert len(vehicles) == int(count[0])
        raw, predictions = [], []
        for vehicle in vehicles:
            if float(vehicle[1]) <= self.vehicle_threshold:
                continue
            crop, region, _ = self.expand_crop(rgb, vehicle)
            if crop is None:
                continue
            assert crop.size, "Official vehicle crop is empty"
            self.db_boxes.clear()
            boxes, _ = self.detector.predict_image([crop])
            assert len(self.db_boxes) == 1
            candidates, scores = self.db_boxes[0]
            scored = []
            for candidate, score in zip(candidates, scores, strict=True):
                filtered = self.detector.filter_tag_det_res(
                    np.asarray([candidate.copy()]), crop.shape
                )
                if len(filtered):
                    scored.append((filtered[0], float(score)))
            assert len(scored) == len(boxes[0])
            used = set()
            for box in boxes[0]:
                selected = next(
                    i for i, (q, _) in enumerate(scored) if i not in used and np.array_equal(q, box)
                )
                used.add(selected)
                global_box = box + np.asarray(region[:2], dtype=box.dtype)
                detection = dict(
                    quad=global_box.tolist(),
                    score=scored[selected][1],
                    vehicle_bbox=region,
                    vehicle_score=float(vehicle[1]),
                )
                raw.append(detection)
                predictions.append(
                    dict(detection, **self._recognize_rgb(self.crop(crop, box.copy())))
                )
        return raw, predictions
