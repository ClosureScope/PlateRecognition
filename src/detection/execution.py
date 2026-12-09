"""Explicit compute precision, independent of image sampling and parameter storage."""

import torch


def configure_fp32(channels_last=False, cudnn_benchmark=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.deterministic = True
    return dict(
        precision="fp32",
        amp=False,
        matmul_allow_tf32=False,
        cudnn_allow_tf32=False,
        cudnn_benchmark=cudnn_benchmark,
        cudnn_deterministic=True,
        memory_format="channels_last" if channels_last else "contiguous",
    )


def configure_execution(precision="fp32", channels_last=False, cudnn_benchmark=False):
    if precision not in ("fp32", "bf16"):
        raise ValueError("Expected fp32 or bf16 precision")
    settings = configure_fp32(channels_last, cudnn_benchmark)
    settings.update(
        precision=precision,
        amp=precision == "bf16",
        autocast_dtype="bfloat16" if precision == "bf16" else None,
        parameter_dtype="float32",
        loss_dtype="float32",
        optimizer_state_dtype="float32",
        gradient_scaling=False,
        framework_fp16_amp=False,
    )
    return settings


def require_bf16_device(device):
    device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
    if device.type != "cuda":
        raise ValueError("BF16 detector execution requires a BF16-capable CUDA device")
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 detector execution requires a BF16-capable CUDA device")


def apply_precision(model, precision):
    if precision == "bf16":
        from ultralytics.nn.tasks import PoseModel

        from .precision import BFloat16PoseModel

        if type(model) not in (PoseModel, BFloat16PoseModel):
            raise ValueError("BF16 execution requires the reviewed PoseModel")
        # Keep parameter names, FP32 storage and the framework's loss API unchanged.
        model.__class__ = BFloat16PoseModel
    elif precision != "fp32":
        raise ValueError("Expected fp32 or bf16 precision")
    return model
