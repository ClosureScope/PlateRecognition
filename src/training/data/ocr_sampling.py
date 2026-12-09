"""Reproducible real rotation and sampling from a fivefold immutable OCR pool.

Returns parent/row IDs for the pending fresh real-crop adapter; never regenerates
synthetic labels or images. Checkpoints resume the same sampling sequence.
"""

import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .artifacts import sha
from .ocr_planning import ORDINARY_VOCABULARY, select_real
from .ocr_planning import POLICY as TAIL_POLICY
from .split_raw import digest

SCHEMA = "final-ocr-dynamic-real-fivefold-single-row-v3"


class OCREpochSampler:
    def __init__(self, parents, synthetic_rows, config):
        self.parents = json.loads(json.dumps(parents))
        self.config = json.loads(json.dumps(config))
        if config.get("schema") != TAIL_POLICY:
            raise ValueError("Expected current single-row OCR sampling configuration")
        if any(p.get("style", "blue:single") not in config["styles"] for p in parents):
            raise ValueError("Only single-row real OCR parents are supported")
        self.synthetic_ids = [r["id"] for r in synthetic_rows]
        if len(set(self.synthetic_ids)) != len(self.synthetic_ids):
            raise ValueError("Duplicate synthetic row ID")
        if len({p["id"] for p in parents}) != len(parents):
            raise ValueError("Duplicate real parent ID")
        groups = {}
        for row in synthetic_rows:
            if row["row_count"] != 1 or row["row_index"] != 0:
                raise ValueError("Only single-row synthetic OCR parents are supported")
            if row["split"] != "train" or row["synthetic"] is not True:
                raise ValueError("Expected fixed synthetic TRAIN rows")
            key = row["parent_plate_id"]
            # Keep only sampling fields, never the large render/geometry payload.
            groups.setdefault(key, []).append(
                {
                    k: row[k]
                    for k in (
                        "id",
                        "row_index",
                        "row_count",
                        "text",
                        "plate_text",
                        "synthetic_family_id",
                        "synthetic_replica",
                        "color_family",
                    )
                }
            )
        families = {}
        for key, siblings in groups.items():
            siblings.sort(key=lambda r: r["row_index"])
            first = siblings[0]
            if (
                len(siblings) != first["row_count"]
                or [r["row_index"] for r in siblings] != list(range(len(siblings)))
                or "".join(r["text"] for r in siblings) != first["plate_text"]
                or any(
                    any(
                        r[k] != first[k]
                        for k in (
                            "plate_text",
                            "synthetic_family_id",
                            "synthetic_replica",
                            "row_count",
                            "color_family",
                        )
                    )
                    for r in siblings
                )
            ):
                raise ValueError("Incomplete/conflicting synthetic siblings")
            candidates = families.setdefault(first["synthetic_family_id"], {})
            replica = first["synthetic_replica"]
            if type(replica) is not int or replica in candidates:
                raise ValueError("Duplicate/invalid synthetic replica")
            candidates[replica] = dict(
                parent_id=key,
                rows=[r["id"] for r in siblings],
                text=first["plate_text"],
                color=first["color_family"],
                row_lengths=[len(r["text"]) for r in siblings],
            )
        self.families = []
        for candidates in families.values():
            if set(candidates) != set(range(5)):
                raise ValueError("Each reference parent requires exactly five fixed candidates")
            variants = [candidates[i] for i in range(5)]
            if any(
                (v["color"], v["row_lengths"]) != (variants[0]["color"], variants[0]["row_lengths"])
                for v in variants
            ):
                raise ValueError("Synthetic candidates changed reference style/row budget")
            self.families.append(variants)
        self.synthetic_usage = np.zeros((len(self.families), 5), dtype=np.int64)
        self.synthetic_previous = None
        self.epoch_row_count = sum(len(f[0]["rows"]) for f in self.families)
        self.identity = digest(
            dict(parents=self.parents, synthetic_rows=synthetic_rows, config=self.config)
        )
        self.usage = np.zeros(len(parents), dtype=np.int64)
        self.epoch = 0
        self.previous = None
        self.cached = None

    @classmethod
    def from_pool(cls, pool, expected_manifest_sha256):
        pool = Path(pool)
        if sha(pool / "manifest.json") != expected_manifest_sha256:
            raise ValueError("Fixed OCR manifest changed")
        manifest = json.loads((pool / "manifest.json").read_text())
        if (
            manifest["schema"] != "final-ordinary-single-row-ocr-synthetic-pool-3"
            or manifest["state"] != "completed"
            or manifest["pool_multiplier"] != 5
        ):
            raise ValueError("Expected completed fixed ordinary OCR pool")
        for name, checksum in manifest["files_sha256"].items():
            path = (pool / name).resolve()
            if not path.is_relative_to(pool.resolve()) or sha(path) != checksum:
                raise ValueError("Fixed OCR planning inputs changed")
        from .disk_rows import DiskRows

        result = cls(
            json.loads((pool / "train-reference.json").read_text()),
            DiskRows.from_jsonl(pool / "records.jsonl", sha(pool / "records.jsonl")),
            json.loads((pool / "config.json").read_text()),
        )
        if (
            manifest["epoch_parent_count"] != len(result.families)
            or manifest["epoch_row_count"] != result.epoch_row_count
            or manifest["parent_count"] != 5 * len(result.families)
            or manifest["count"] != 5 * result.epoch_row_count
        ):
            raise ValueError("Fixed OCR pool/epoch budget mismatch")
        return result

    def _synthetic_draw(self, epoch):
        seed = self.config["seed"] + 400001 + epoch - 1
        rng = np.random.default_rng(seed)
        available = self.synthetic_usage == self.synthetic_usage.min(axis=1, keepdims=True)
        if self.synthetic_previous is not None:
            previous = np.asarray(self.synthetic_previous, dtype=np.int64)
            can_change = available.sum(axis=1) > 1
            available[np.flatnonzero(can_change), previous[can_change]] = False
        keys = rng.random(available.shape)
        keys[~available] = np.inf
        chosen = np.argmin(keys, axis=1)
        self.synthetic_usage[np.arange(len(chosen)), chosen] += 1
        self.synthetic_previous = chosen.tolist()
        return seed

    def plan(self, epoch):
        if type(epoch) is not int or epoch < 1:
            raise ValueError("Positive epoch required")
        if epoch < self.epoch:
            raise ValueError("Cannot rewind sampling; use a separate sampler for diagnostics")
        if epoch == self.epoch:
            return json.loads(json.dumps(self.cached))
        for number in range(self.epoch + 1, epoch + 1):
            selected, detail = select_real(
                self.parents, self.config, number, self.usage, self.previous
            )
            self.usage[selected] += 1
            synthetic_seed = self._synthetic_draw(number)
            self.previous = selected
            self.epoch = number
        real = Counter("".join(self.parents[i]["text"] for i in selected))
        synthetic = [
            family[index]
            for family, index in zip(self.families, self.synthetic_previous, strict=True)
        ]
        synthetic_ids = [row for candidate in synthetic for row in candidate["rows"]]
        counts = Counter("".join(candidate["text"] for candidate in synthetic))
        result = dict(
            schema=SCHEMA,
            epoch=epoch,
            seed=detail["seed"],
            real_parent_ids=[self.parents[i]["id"] for i in selected],
            synthetic_seed=synthetic_seed,
            synthetic_parent_ids=[c["parent_id"] for c in synthetic],
            synthetic_row_ids=synthetic_ids,
            synthetic_parent_count=len(synthetic),
            synthetic_row_count=len(synthetic_ids),
            synthetic_membership_sha256=digest(synthetic_ids),
            synthetic_usage_sha256=digest(self.synthetic_usage.tolist()),
            synthetic_character_counts={c: counts[c] for c in ORDINARY_VOCABULARY},
            real_character_counts={c: real[c] for c in ORDINARY_VOCABULARY},
            mixed_character_counts={c: real[c] + counts[c] for c in ORDINARY_VOCABULARY},
            cumulative_usage_sha256=digest(self.usage.tolist()),
            frequency_note=(
                "Fivefold fixed pool; unchanged epoch parent/row budgets; "
                "actual frequencies vary with real and synthetic rotation"
            ),
            selection=detail,
        )
        result["plan_sha256"] = digest(result)
        self.cached = result
        return json.loads(json.dumps(result))

    def state_dict(self):
        return dict(
            schema=SCHEMA,
            identity=self.identity,
            epoch=self.epoch,
            usage=self.usage.tolist(),
            synthetic_usage=self.synthetic_usage.tolist(),
            synthetic_previous=(
                None if self.synthetic_previous is None else list(self.synthetic_previous)
            ),
            previous=None if self.previous is None else list(self.previous),
        )

    def load_state_dict(self, state):
        if (
            state["schema"] != SCHEMA
            or state["identity"] != self.identity
            or type(state["epoch"]) is not int
            or state["epoch"] < 0
        ):
            raise ValueError("OCR sampling recovery identity mismatch")
        # Replay metadata only to validate the checkpoint's complete selection lineage.
        replay = copy.deepcopy(self)
        replay.usage[:] = 0
        replay.synthetic_usage[:] = 0
        replay.synthetic_previous = None
        replay.epoch, replay.previous, replay.cached = 0, None, None
        if state["epoch"]:
            replay.plan(state["epoch"])
        if state != replay.state_dict():
            raise ValueError("OCR sampling recovery usage/selection mismatch")
        self.usage, self.epoch = replay.usage, replay.epoch
        self.previous, self.cached = replay.previous, replay.cached
        self.synthetic_usage = replay.synthetic_usage
        self.synthetic_previous = replay.synthetic_previous
