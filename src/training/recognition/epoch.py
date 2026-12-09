"""One native Color/SVTR training epoch, with sample-accurate numerical journals."""

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from plate_recognition.recognition.sequence.model import decode, edit_distance

from .evaluation import color_counts
from .state import Progress, append


@dataclass
class EpochTrainer:
    job: dict
    dataset: object
    loader: object
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    criterion: torch.nn.Module
    device: torch.device
    output: Path
    elapsed: Callable[[], float]
    progress: Progress

    def run(self, epoch):
        job, dataset, loader = self.job, self.dataset, self.loader
        model, optimizer, criterion = self.model, self.optimizer, self.criterion
        device, output = self.device, self.output
        classification = job["task"] == "plate_color"
        step, update = self.progress.step, self.progress.update
        lr = optimizer.param_groups[0]["lr"]
        optimizer.zero_grad(set_to_none=True)
        total_loss, count, exact, edits, chars = 0.0, 0, 0, 0, 0
        train_confusion = torch.zeros(len(dataset.classes), len(dataset.classes), dtype=torch.long)
        for batch_index, (images, sizes, targets, target_lengths, rows) in enumerate(loader):
            amp = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda"
                else contextlib.nullcontext()
            )
            with amp:
                result = model(
                    images.to(device, non_blocking=job.get("pin_memory", False)),
                    sizes.to(device, non_blocking=job.get("pin_memory", False)),
                )
            batch_start_counts = exact, edits, chars
            if classification:
                logits = result.float()
                loss = criterion(logits, targets.to(device))
            else:
                log_probs, lengths = result
                lengths_cpu = lengths.cpu()
                required = [
                    len(r["text"])
                    + sum(a == b for a, b in zip(r["text"], r["text"][1:], strict=False))
                    for r in rows
                ]
                if any(a < b for a, b in zip(lengths_cpu.tolist(), required, strict=True)):
                    raise ValueError("Insufficient CTC steps; pad inputs, never shrink them")
                per_line = criterion(log_probs, targets.to(device), lengths_cpu, target_lengths)
                weights = per_line.new_tensor([r.get("row_loss_weight", 1.0) for r in rows])
                loss = ((per_line / target_lengths.to(device).clamp_min(1)) * weights).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            group_start = batch_index // job["accumulation"] * job["accumulation"]
            divisor = min(job["accumulation"], len(loader) - group_start)
            (loss / divisor).backward()
            grad = None
            if (batch_index + 1) % job["accumulation"] == 0 or batch_index + 1 == len(loader):
                grad = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update += 1
            # Metrics depend only on the saved pre-update outputs. Running
            # CPU decoding after backward avoids stalling backward launch.
            if classification:
                predictions = logits.argmax(-1).cpu()
                exact += int((predictions == targets).sum())
                train_confusion += color_counts(targets, predictions, len(dataset.classes))
            else:
                for truth, pred in zip(
                    [r["text"] for r in rows],
                    decode(log_probs, lengths_cpu, dataset.vocabulary),
                    strict=True,
                ):
                    exact += int(truth == pred)
                    edits += edit_distance(truth, pred)
                    chars += len(truth)
            step += 1
            self.progress.step, self.progress.update = step, update
            loss_value = float(loss.detach())
            total_loss += loss_value * len(rows)
            count += len(rows)
            append(
                output / "batches.jsonl",
                {
                    "run": output.name,
                    "epoch": epoch,
                    "global_step": step,
                    "optimizer_step": update,
                    "train_loss": loss_value,
                    "examples": len(rows),
                    "dynamic_augmentation": [r.get("dynamic_augmentation") for r in rows],
                    "correct": exact - batch_start_counts[0],
                    "train_exact": (exact - batch_start_counts[0]) / len(rows),
                    "edit_errors": edits - batch_start_counts[1] if not classification else None,
                    "characters": chars - batch_start_counts[2] if not classification else None,
                    "train_cer": (edits - batch_start_counts[1]) / (chars - batch_start_counts[2])
                    if chars > batch_start_counts[2]
                    else None,
                    "loss_component": "cross_entropy" if classification else "ctc",
                    "lr": lr,
                    "gradient_norm": grad,
                    "elapsed_seconds": self.elapsed(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated()
                    if device.type == "cuda"
                    else None,
                    "sample_ids": [r["id"] for r in rows],
                    "dimensions": [
                        {
                            k: r.get(k)
                            for k in [
                                "source_dimensions",
                                "crop_dimensions",
                                "valid_content_dimensions",
                                "model_input_dimensions",
                            ]
                        }
                        for r in rows
                    ],
                },
            )
            if (batch_index + 1) % 100 == 0:
                print(
                    f"epoch={epoch} batch={batch_index + 1}/{len(loader)} "
                    f"loss={total_loss / count:.4f}",
                    flush=True,
                )

        return dict(
            run=output.name,
            epoch=epoch,
            global_step=step,
            optimizer_step=update,
            train_examples=count,
            train_loss=total_loss / count,
            loss_component="cross_entropy" if classification else "ctc",
            train_exact=exact / count,
            train_correct=exact,
            train_edit_errors=edits if not classification else None,
            train_characters=chars if not classification else None,
            train_cer=edits / chars if chars else None,
            lr=lr,
        ), train_confusion
