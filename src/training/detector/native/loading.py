"""Bounded native batch prefetch with explicit epochs and isolated CPU workers."""

import time

import cv2
import torch
from torch.utils.data import DataLoader

from .data import collate_native


def initialize_worker(worker_id):
    # Outer DataLoader parallelism owns the CPU budget; avoid nested OpenCV/torch pools.
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class EpochBatches:
    def __init__(self, batches):
        self.batches = batches

    def __iter__(self):
        epoch = self.batches.sampler.epoch + 1
        for batch in self.batches:
            yield [(index, epoch) for index in batch]

    def __len__(self):
        return len(self.batches)


class NativeLoader(DataLoader):
    def close(self):
        if self._iterator is not None:
            self._iterator._shutdown_workers()
            self._iterator = None

    def __iter__(self):
        iterator = super().__iter__()
        while True:
            started = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                return
            batch["native_loader_wait_seconds"] = time.perf_counter() - started
            yield batch


def native_loader(dataset, batches, workers=0, prefetch=2, pin_memory=False):
    if type(workers) is not int or workers < 0 or type(prefetch) is not int or prefetch < 1:
        raise ValueError("Native loader requires nonnegative workers and positive prefetch")
    options = {}
    if workers:
        if len(dataset) > 10000 and dataset.consumer.meta.get("schema") == (
            "final-native-detector-release-1"
        ):
            dataset.pack_worker_rows()
        options.update(
            multiprocessing_context="spawn",  # Never fork an initialized CUDA runtime.
            persistent_workers=True,
            prefetch_factor=prefetch,
            worker_init_fn=initialize_worker,
        )
    return NativeLoader(
        dataset,
        batch_sampler=EpochBatches(batches),
        collate_fn=collate_native,
        num_workers=workers,
        pin_memory=pin_memory,
        **options,
    )
