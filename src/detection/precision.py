"""BF16 network prediction with FP32 loss inputs and checkpoint parameters."""

import torch
from ultralytics.nn.tasks import PoseModel


def float_predictions(value):
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {key: float_predictions(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(float_predictions(item) for item in value)
    if isinstance(value, list):
        return [float_predictions(item) for item in value]
    return value


class BFloat16PoseModel(PoseModel):
    def predict(self, x, *args, **kwargs):
        # PoseModel.loss calls predict via forward; assignment and all loss terms
        # therefore run outside autocast on these explicitly FP32 predictions.
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            predictions = super().predict(x, *args, **kwargs)
        return float_predictions(predictions)
