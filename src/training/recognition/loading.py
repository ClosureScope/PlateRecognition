"""Explicit native data-loading settings, without changing membership or image pixels."""


def loader_options(job, *, validation=False):
    workers = job.get("validation_workers", 0) if validation else job.get("loader_workers", 0)
    if type(workers) is not int or not 0 <= workers <= 4:
        raise ValueError("Reviewed data loader workers must be an integer from0to4")
    pin = job.get("pin_memory", False) and str(job["device"]).startswith("cuda")
    options = dict(num_workers=workers, pin_memory=pin)
    if workers:
        options.update(persistent_workers=True, multiprocessing_context="spawn", prefetch_factor=2)
    return options


class CompactCollator:
    """Keep pixels/targets identical while avoiding rich annotation IPC on every step."""

    fields = (
        "id",
        "text",
        "row_text",
        "plate_text",
        "parent_plate_id",
        "row_index",
        "row_count",
        "row_loss_weight",
        "color_family",
        "group_id",
        "source_dimensions",
        "crop_dimensions",
        "valid_content_dimensions",
        "model_input_dimensions",
        "dynamic_augmentation",
    )

    def __init__(self, collator):
        self.collator = collator

    def __call__(self, items):
        images, sizes, targets, lengths, rows = self.collator(items)
        return (
            images,
            sizes,
            targets,
            lengths,
            [{key: row[key] for key in self.fields if key in row} for row in rows],
        )


def configured_collator(collator, job):
    return (
        CompactCollator(collator)
        if job.get("compact_metadata", False) and not isinstance(collator, CompactCollator)
        else collator
    )


def validation_iterator(loader):
    """Reuse workers while preserving the old per-evaluation Torch RNG draw.

    A fresh DataLoader iterator consumes one int64 base seed even without workers.
    Persistent iterator resets skip that draw. Reproduce it so validation loading
    never changes subsequent training dropout or checkpoint RNG state. Validation
    datasets here have no stochastic transforms; batch ordering is unchanged.
    """
    import torch

    if loader.persistent_workers and loader._iterator is not None:
        torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
    return iter(loader)


def close_loader(loader):
    """Release persistent workers on completion, interruption and benchmark exit."""
    iterator = getattr(loader, "_iterator", None)
    if iterator is not None:
        iterator._shutdown_workers()
        loader._iterator = None
