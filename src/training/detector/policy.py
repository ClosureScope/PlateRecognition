"""Reorder the exact selected multiset; never resize or drop a scene."""

import json
import random
from collections import defaultdict
from pathlib import Path


def load_policy(path, effective, precision="fp32"):
    policy = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
    if (
        policy.get("schema") != f"native-{precision}-shape-batches-1"
        or policy.get("precision") != precision
        or policy.get("effective_batch") != effective
    ):
        raise ValueError("Explicit precision batch policy/effective batch mismatch")
    if policy.get("fallback_batch") != 1 or not policy.get("batches"):
        raise ValueError("Unknown native dimensions must fall back to batch1")
    for key, value in policy["batches"].items():
        dims = key.split("x")
        if (
            len(dims) != 2
            or any(not d.isdigit() or int(d) < 1 for d in dims)
            or type(value) is not int
            or value < 1
            or effective % value
        ):
            raise ValueError("Batch sizes must divide the effective batch")
    return policy


class ShapeBatches:
    def __init__(self, sampler, dataset, policy):
        self.sampler, self.dataset, self.policy = sampler, dataset, policy
        self.cached_epoch, self.cached = None, None

    def batches(self):
        if self.cached_epoch == self.sampler.epoch:
            return self.cached
        groups = defaultdict(list)
        for index in self.sampler.indices():
            row = self.dataset.rows[index]
            from plate_recognition.detection.resolution import content_wh

            groups[
                content_wh(row["width"], row["height"], getattr(self.dataset, "long_edge", None))
            ].append(index)
        rng = random.Random(self.sampler.seed + self.sampler.epoch)
        batches = []
        for (w, h), indices in sorted(groups.items()):
            rng.shuffle(indices)
            size = self.policy["batches"].get(f"{w}x{h}", 1)
            batches.extend(indices[i : i + size] for i in range(0, len(indices), size))
        rng.shuffle(batches)
        # Split a physical batch at an optimizer boundary: never exceed effective64.
        result, remaining = [], self.policy["effective_batch"]
        for batch in batches:
            while batch:
                take = min(remaining, len(batch))
                result.append(batch[:take])
                batch = batch[take:]
                remaining -= take
                if not remaining:
                    remaining = self.policy["effective_batch"]
        self.cached_epoch, self.cached = self.sampler.epoch, result
        return result

    def __iter__(self):
        yield from self.batches()

    def __len__(self):
        return len(self.batches())
