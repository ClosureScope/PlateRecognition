"""Balance real Color TRAIN to its yellow parent count without replacement."""

import random
from collections import Counter

from torch.utils.data import Sampler

from plate_recognition.training.recognition.batching import shape_batches

from .split_raw import digest

SCHEMA = "final-color-yellow-train-balanced-v1"
COLORS = ("blue", "green", "yellow")


class ColorEpochBatches(Sampler):
    """All yellow TRAIN plates plus equally many fresh blue/green plates each epoch.

    Membership is a pure function of pinned parents, seed and the one-based epoch;
    restoring a completed epoch needs no replay or mutable usage counters.
    Shape bucketing only reorders the selected indices and never alters pixels.
    """

    def __init__(self, dataset, batch_size, seed, policy=None):
        if dataset.task != "plate_color" or dataset.fingerprint.get("split") != "train":
            raise ValueError("Color sampling requires the real TRAIN split")
        if dataset.classes != list(COLORS):
            raise ValueError("Color classes must be blue/green/yellow")
        if type(batch_size) is not int or batch_size < 1 or type(seed) is not int:
            raise ValueError("Positive batch size and integer seed required")
        if policy is not None and (
            policy.get("schema") != SCHEMA
            or policy.get("split") != "train"
            or policy.get("synthetic") is not False
            or policy.get("replacement_within_epoch") is not False
            or policy.get("reference_color") != "yellow"
        ):
            raise ValueError("Expected yellow-TRAIN-based Color sampling policy")
        self.dataset, self.batch_size, self.seed = dataset, batch_size, seed
        self.epoch = 1
        self.pools = {color: [] for color in COLORS}
        ids, parents = set(), set()
        for index, row in enumerate(dataset.rows):
            color = row["color_family"]
            if (
                row["split"] != "train"
                or row.get("synthetic") is not False
                or color not in self.pools
                or row.get("layout", "single") != "single"
                or row.get("parent_layout", "single") != "single"
                or row.get("row_count", 1) != 1
            ):
                raise ValueError("Only real single-row blue/green/yellow TRAIN plates may enter")
            if row["color_index"] != COLORS.index(color):
                raise ValueError("Color index/family mismatch")
            parent = row.get("parent_plate_id") or row["id"]
            if row["id"] in ids or parent in parents:
                raise ValueError("Duplicate Color row or parent plate")
            ids.add(row["id"])
            parents.add(parent)
            self.pools[color].append(index)
        for indices in self.pools.values():
            indices.sort(key=lambda i: dataset.rows[i]["id"])
        self.per_color = len(self.pools["yellow"])
        if not self.per_color:
            raise ValueError("At least one real yellow TRAIN plate is required")
        for color in ("blue", "green"):
            if len(self.pools[color]) < self.per_color:
                raise ValueError(
                    f"Insufficient {color} TRAIN plates; no replacement or VAL/TEST use"
                )
        self.identity = digest(
            dict(
                schema=SCHEMA,
                seed=seed,
                batch_size=batch_size,
                pools={c: self.pool_rows(indices) for c, indices in self.pools.items()},
            )
        )
        self._cached_epoch, self._cached = None, None

    def pool_rows(self, indices):
        for index in indices:
            yield self.dataset.rows[index]

    def _plan(self, epoch):
        if type(epoch) is not int or epoch < 1:
            raise ValueError("Color epochs start at one")
        epoch_seed = self.seed + epoch - 1
        rng = random.Random(epoch_seed)
        chosen = {
            color: list(indices) if color == "yellow" else rng.sample(indices, self.per_color)
            for color, indices in self.pools.items()
        }
        order = [i for indices in chosen.values() for i in indices]
        batches = shape_batches(order, self.dataset.rows, "plate_color", self.batch_size, rng)
        ids = [self.dataset.rows[i]["id"] for batch in batches for i in batch]
        summary = dict(
            schema=SCHEMA,
            epoch=epoch,
            seed=epoch_seed,
            samples=len(ids),
            per_color=self.per_color,
            color_counts=dict(Counter(self.dataset.rows[i]["color_family"] for i in order)),
            eligible_train_counts={c: len(indices) for c, indices in self.pools.items()},
            selected_ids_sha256=digest(ids),
            selected_color_ids_sha256={
                c: digest(sorted(self.dataset.rows[i]["id"] for i in indices))
                for c, indices in chosen.items()
            },
            all_yellow_train_used=True,
            replacement_within_epoch=False,
            split="train",
        )
        return batches, summary

    def _current(self):
        if self._cached_epoch != self.epoch:
            self._cached = self._plan(self.epoch)
            self._cached_epoch = self.epoch
        return self._cached

    def __iter__(self):
        yield from self._current()[0]

    def __len__(self):
        return (3 * self.per_color + self.batch_size - 1) // self.batch_size

    def audit(self):
        return self._current()[1].copy()

    def state_dict(self):
        return dict(
            schema=SCHEMA,
            identity=self.identity,
            epoch=self.epoch,
            selected_ids_sha256=self.audit()["selected_ids_sha256"],
        )

    def load_state_dict(self, state):
        if state.get("schema") != SCHEMA or state.get("identity") != self.identity:
            raise ValueError("Color sampling data/configuration changed")
        batches, summary = self._plan(state["epoch"])
        if state.get("selected_ids_sha256") != summary["selected_ids_sha256"]:
            raise ValueError("Color sampling recovery membership mismatch")
        self.epoch = state["epoch"]
        self._cached_epoch, self._cached = self.epoch, (batches, summary)
