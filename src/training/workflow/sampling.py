"""Exact Color quotas and stateful fivefold OCR selection before shape batching."""

import random
from collections import Counter
from itertools import islice

from torch.utils.data import Sampler

from plate_recognition.training.data.color_sampling import ColorEpochBatches
from plate_recognition.training.recognition.batching import shape_batches


class ColorTrainingBatches(ColorEpochBatches):
    """Pass the absolute epoch to persistent workers for real Color augmentation."""

    def __iter__(self):
        for batch in super().__iter__():
            yield [(index, self.epoch) for index in batch]


def make_batches(dataset, job):
    if dataset.task == "plate_color":
        return ColorTrainingBatches(dataset, job["batch_size"], job["seed"], job["color_sampling"])
    return OCREpochBatches(dataset, job)


class OCREpochBatches(Sampler):
    def __init__(self, dataset, job):
        self.dataset, self.job = (dataset, job)
        self.sampler = dataset.sampler
        self.lookup = {r["id"]: i for i, r in enumerate(dataset.rows)}
        self.parents = {
            r["parent_plate_id"]: i for i, r in enumerate(islice(dataset.rows, dataset.real_count))
        }
        self.epoch, self.cached_epoch, self.cached = (1, None, None)

    def batches(self):
        if self.cached_epoch != self.epoch:
            plan = self.sampler.plan(self.epoch)
            order = [self.parents[key] for key in plan["real_parent_ids"]] + [
                self.lookup[key] for key in plan["synthetic_row_ids"]
            ]
            if len(order) != len(set(order)):
                raise ValueError("Final epoch contains duplicate rows")
            self.cached = shape_batches(
                order,
                self.dataset.rows,
                self.dataset.task,
                self.job["batch_size"],
                random.Random(self.job["seed"] + self.epoch - 1),
            )
            self.cached_epoch = self.epoch
        return self.cached

    def __len__(self):
        return len(self.batches())

    def __iter__(self):
        for batch in self.batches():
            yield [(i, self.epoch) for i in batch]

    def audit(self):
        self.batches()
        indices = [i for b in self.cached for i in b]
        return dict(
            final_sampling=self.sampler.plan(self.epoch),
            actual_color_counts=dict(
                Counter(self.dataset.rows[i]["color_family"] for i in indices)
            ),
            actual_synthetic_rows=sum(self.dataset.rows[i]["synthetic"] for i in indices),
        )

    def state_dict(self):
        self.batches()
        return self.sampler.state_dict()

    def load_state_dict(self, state):
        self.sampler.load_state_dict(state)
        self.epoch, self.cached_epoch, self.cached = (state["epoch"], None, None)
