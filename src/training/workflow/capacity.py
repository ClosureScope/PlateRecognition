"""Conservative native canvas probes using synthetic tensors; no real training weights saved."""

import contextlib
import time
from pathlib import Path

import torch

from plate_recognition.recognition.color.model import PlateColorCNN
from plate_recognition.recognition.sequence.native import build_native
from plate_recognition.training.data.artifacts import ROOT, sha, write
from plate_recognition.training.recognition.batching import input_extent
from plate_recognition.training.recognition.state import sources

from .data import TaskDataset
from .jobs import validate_job
from .recipe import read


def capacity_plan(job):
    validate_job(job)
    shapes, datasets = ({}, {})
    for split in ("train", "validation"):
        dataset = TaskDataset(job, split)
        extents = [input_extent(r, job["task"]) for r in dataset.rows]
        width, height = (max((w for w, h in extents)), max((h for w, h in extents)))
        shapes[split] = dict(
            width=width,
            height=height,
            batch=job["batch_size"],
            possible_rows=len(dataset),
            canvas="independent maximum width and height; pad only",
        )
        datasets[split] = dataset.fingerprint
    return dict(
        schema="final-native-capacity-plan-1",
        architecture=job["architecture"],
        shapes=shapes,
        datasets=datasets,
        input_resize=False,
        real_pixels_read=False,
        task_training_started=False,
        limitation="Conservative synthetic envelope; real pilot still required",
    )


def measure_capacity(job_path, output):
    """Explicit GPU action. Three discarded AdamW steps plus inference at the VAL envelope."""
    job_path, output = (Path(job_path).resolve(), Path(output).resolve())
    job = read(job_path)
    plan = capacity_plan(job)
    device = torch.device(job["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Capacity measurement requires the target CUDA GPU; no CPU fallback")
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(
        plan,
        state="running",
        job_sha256=sha(job_path),
        source_sha256=sources(),
        torch=str(torch.__version__),
        locks={p: sha(ROOT / p) for p in ("uv.lock", "environments/cuda128/uv.lock")},
        gpu=torch.cuda.get_device_name(device),
        vram_bytes=torch.cuda.get_device_properties(device).total_memory,
        precision="autocast-bfloat16 with float32 losses and AdamW state",
        weights_saved=False,
        real_pilot_passed=False,
    )
    write(output / "capacity.json", receipt)
    try:
        torch.set_num_threads(job["threads"])
        torch.manual_seed(job["seed"])
        color = job["task"] == "plate_color"
        model = (
            PlateColorCNN(classes=["blue", "green", "yellow"])
            if color
            else build_native(job["architecture"], 66)
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=job["lr"], weight_decay=job["weight_decay"]
        )
        torch.cuda.reset_peak_memory_stats(device)

        def tensor_batch(split):
            shape = plan["shapes"][split]
            n, w, h = (shape["batch"], shape["width"], shape["height"])
            return (
                torch.zeros(n, 3, h, w, device=device),
                torch.tensor([[w, h]], device=device).repeat(n, 1),
            )

        images, sizes = tensor_batch("train")
        model.train()
        timings = []
        for index in range(3):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            started = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(images, sizes)
            if color:
                loss = torch.nn.functional.cross_entropy(
                    result.float(), torch.zeros(len(images), dtype=torch.long, device=device)
                )
            else:
                log_probs, lengths = result
                targets = torch.arange(1, 8, device=device).repeat(len(images))
                loss = torch.nn.functional.ctc_loss(
                    log_probs,
                    targets,
                    lengths.cpu(),
                    torch.full((len(images),), 7, dtype=torch.long),
                    zero_infinity=False,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite synthetic capacity loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize(device)
            if index:
                timings.append(time.monotonic() - started)
            del result, loss
        del images, sizes
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        images, sizes = tensor_batch("validation")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(images, sizes)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_reserved(device)
        receipt.update(
            state="passed" if peak <= 0.85 * receipt["vram_bytes"] else "over_budget",
            peak_reserved_bytes=peak,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            maximum_vram_fraction=0.85,
            synthetic_train_examples_per_second=2 * job["batch_size"] / sum(timings),
        )
    except torch.cuda.OutOfMemoryError:
        receipt.update(
            state="oom",
            action="Adjust physical batch/accumulation or padding groups; preserve native pixels",
        )
    except BaseException as error:
        receipt.update(state="failed", error=repr(error))
        raise
    finally:
        write(output / "capacity.json", receipt)
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    return receipt
