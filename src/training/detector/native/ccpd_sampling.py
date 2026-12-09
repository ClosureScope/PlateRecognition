"""TRAIN-only CCPD directory quotas with deterministic, usage-balanced rotation."""

import hashlib
import math
from collections import defaultdict

import numpy as np

MODE = "ccpd_subset_rotation"
SUBSETS = frozenset(
    "ccpd_base ccpd_blur ccpd_challenge ccpd_db ccpd_fn ccpd_np "
    "ccpd_rotate ccpd_tilt ccpd_weather".split()
)


class CCPDSubsetRotation:
    """A seeded circular queue per subset; cumulative record usage differs by at most one.

    The frozen row order, seed and absolute zero-based epoch fully determine membership.
    No mutable RNG/usage state is required for completed-epoch recovery.
    """

    def __init__(self, rows, seed, policy):
        if set(policy) != {"mode", "ccpd_subset_cap"} or policy["mode"] != MODE:
            raise ValueError("CCPD rotation requires mode and ccpd_subset_cap only")
        cap = policy["ccpd_subset_cap"]
        if type(cap) is not int or cap < 1:
            raise ValueError("ccpd_subset_cap must be a positive integer")
        self.seed, self.cap = seed, cap
        pools = defaultdict(list)
        for index, row in enumerate(rows):
            if row.get("split") != "train":
                raise ValueError("CCPD rotation accepts TRAIN scenes only")
            family = row.get("source_id", row.get("dataset"))
            if family == "ccpd":
                parts = row["id"].split("/")
                if len(parts) < 3 or parts[0] != "ccpd" or parts[1] not in SUBSETS:
                    raise ValueError("CCPD scene must identify an admitted original subset")
                key = "ccpd/" + parts[1]
            elif family in ("ccpd-green", "crpd"):
                key = family
            else:
                raise ValueError("CCPD rotation requires the three final raw source families")
            pools[key].append(index)
        self.pools = {}
        for key, indices in sorted(pools.items()):
            count = min(len(indices), cap) if key.startswith("ccpd/") else len(indices)
            salt = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")
            order = np.random.default_rng(np.random.SeedSequence([seed, salt])).permutation(indices)
            self.pools[key] = (order, count)

    def __len__(self):
        return sum(count for _, count in self.pools.values())

    def indices(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Absolute epoch must be a nonnegative integer")
        selected = []
        for order, count in self.pools.values():
            offsets = (epoch * count + np.arange(count)) % len(order)
            selected.extend(order[offsets].tolist())
        return np.random.default_rng(self.seed + epoch).permutation(selected).tolist()

    def summary(self, epoch):
        return dict(
            ccpd_subset_cap=self.cap,
            sampling_epoch=epoch + 1,
            rotation="seeded-circular-queues-v1",
            recovery="pinned row order, seed and absolute epoch; no mutable sampling state",
            duplicate_policy="record quotas; inherited cross-directory SHA copies remain eligible",
            subsets={
                key: dict(
                    train_pool=len(order),
                    scenes_per_epoch=count,
                    all_retained=count == len(order),
                    first_coverage_epochs=math.ceil(len(order) / count),
                )
                for key, (order, count) in self.pools.items()
            },
        )
