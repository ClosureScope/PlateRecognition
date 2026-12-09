"""Three-class Color inference with phase-specific crop scaling, independent of OCR."""

import torch

from plate_recognition.preprocessing.ocr_scale import load_policy, prepare_ocr_input

from .inputs import collate_rgb
from .model import CLASSES, PlateColorCNN


class ColorReader:
    def __init__(self, checkpoint, device="cpu", phase="inference"):
        self.input_policy = load_policy(phase)
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        job = state["config"]["job"]
        if job["task"] != "plate_color" or job["architecture"] != "plate-color-cnn":
            raise ValueError("Expected the final native Color checkpoint")
        self.classes = tuple(state["config"]["color_classes"])
        if self.classes != CLASSES:
            raise ValueError("Expected original blue/green/yellow output order")
        self.model = PlateColorCNN(classes=self.classes)
        self.model.load_state_dict(state["model"], strict=True)
        self.model = self.model.float().to(self.device).eval()

    @torch.inference_mode()
    def predict(self, rgb):
        rgb, scaling = prepare_ocr_input(rgb, self.input_policy)
        batch = collate_rgb([rgb])
        dimensions = dict(batch.dimensions[0])
        dimensions.update(scaling)
        dimensions.update(
            crop_dimensions=scaling["source_crop_dimensions"],
            input_resize=scaling["resampled"],
        )
        logits = self.model(batch.images.to(self.device), batch.sizes.to(self.device))
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite Color output")
        probabilities = logits.float().softmax(-1)[0].cpu().tolist()
        index = int(logits.argmax(-1)[0])
        return dict(
            color=self.classes[index],
            color_probabilities=probabilities,
            color_classes=list(self.classes),
            color_input=dimensions,
        )

    def __call__(self, rgb):
        return self.predict(rgb)["color"]
