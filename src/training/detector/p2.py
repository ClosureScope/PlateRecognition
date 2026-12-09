"""Add a stride4 pose branch while preserving the pinned P3/P4/P5 feature paths."""

from plate_recognition.paths import PROJECT as PROJECT_ROOT
from plate_recognition.training.plate_detector.data import sha256

P2_CONFIG = PROJECT_ROOT / "configs/models/yolo11s-pose-p2.yaml"
P2_ARCHITECTURE = "yolo11s-pose-p2"


def build_p2(factory, source):
    """Transfer only unchanged generic COCO feature layers; all pose heads are fresh.

    Original Pose23 is replaced by parameter-free Upsample23. Consequently no
    source head key can accidentally match a new head, even when shapes coincide.
    The final four-scale Pose26 predicts one plate class and four corner points.
    """
    target = factory(str(P2_CONFIG), task="pose")
    target.model.load(source.model)
    original = source.model.state_dict()
    copied = []
    for name, value in target.model.state_dict().items():
        layer = int(name.split(".")[1])
        if layer <= 22:
            if name not in original or not value.equal(original[name]):
                raise ValueError("Generic feature transfer failed: " + name)
            copied.append(name)
    if target.model.stride.tolist() != [4.0, 8.0, 16.0, 32.0]:
        raise ValueError("P2 model must expose stride4/8/16/32")
    if target.model.model[-1].nc != 1 or target.model.model[-1].kpt_shape != [4, 3]:
        raise ValueError("Expected one plate class and four corner keypoints")
    return target, dict(
        architecture=P2_ARCHITECTURE,
        config=str(P2_CONFIG.relative_to(PROJECT_ROOT)),
        config_sha256=sha256(P2_CONFIG),
        feature_strides=[4, 8, 16, 32],
        copied_generic_feature_tensors=copied,
        copied_generic_feature_elements=sum(original[k].numel() for k in copied),
        new_pose_heads="all four scales freshly initialized; no COCO human head transfer",
        new_feature_branch="P3 layer16 upsample + backbone P2 layer2 -> C3k2 layer25",
    )
