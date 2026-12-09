"""Joint whole-plate quotas and tail-first synthesis, using TRAIN metadata only."""

import random
from collections import Counter

import numpy as np

from plate_recognition.recognition.sequence.native import ORDINARY_VOCABULARY
from plate_recognition.training.synthesis.synthetic import LETTERS, PROVINCES

ALNUM = LETTERS + "0123456789"
STYLES = ("blue:single", "green:single", "yellow:single")

POLICY = "ordinary-single-row-ocr-joint-tail-v4"


def select_joint(parents, config, epoch, usage, previous, sample_provinces):
    """Allocate the A budget proportionally, then satisfy all quotas exactly."""
    caps = config["real_province_caps"]
    target = config["A_target"]
    probe = dict(config, A_target=10**12)
    initial, _ = sample_provinces(parents, probe, epoch, usage)
    total_a = sum(parents[i]["text"].count("A") for i in initial)
    cap_indices = [i for i, p in enumerate(parents) if p["text"][0] in caps]
    capped = [parents[i] for i in cap_indices]
    capped_a = sum(parents[i]["text"].count("A") for i in initial if parents[i]["text"][0] in caps)
    budget = round(target * capped_a / total_a) if total_a else 0
    cap_usage = None if usage is None else np.asarray(usage)[cap_indices]
    chosen, detail = sample_provinces(capped, dict(config, A_target=budget), epoch, cap_usage)
    # A proportional allocation can fall below a province's unavoidable A count.
    if detail["minimum_achievable_A"] > target:
        raise ValueError("Province quotas require more A occurrences than the global target")
    selected = [cap_indices[i] for i in chosen]
    others = [i for i, p in enumerate(parents) if p["text"][0] not in caps]
    selected.extend(others)
    actual = sum(parents[i]["text"].count("A") for i in selected)
    if actual < target:
        raise ValueError("Insufficient A occurrences to reach the exact requested target")
    rng = np.random.default_rng(config["seed"] + epoch - 1)
    pool = [i for i in others if "A" in parents[i]["text"]]
    removed = set()
    for index in rng.permutation(pool):
        cost = parents[index]["text"].count("A")
        if cost <= actual - target:
            removed.add(int(index))
            actual -= cost
        if actual == target:
            break
    if actual != target:
        raise ValueError("Cannot reach exact A target with this joint random allocation")
    selected = sorted(i for i in selected if i not in removed)
    counts = Counter("".join(parents[i]["text"] for i in selected))
    if any(counts[p] != quota for p, quota in caps.items()) or counts["A"] != target:
        raise ValueError("Joint province/A constraints were not met")
    return selected, dict(
        epoch=epoch,
        seed=config["seed"] + epoch - 1,
        requested_A_target=target,
        actual_A=actual,
        A_target_feasible=True,
        capped_A_budget=budget,
        capped_actual_A=detail["actual_A"],
        removed_other_parents=len(removed),
        selection_changed=None if previous is None else selected != sorted(previous),
        policy=POLICY,
    )


def tail_labels(real, config, provinces, letters, waterfill):
    """Exact province gaps and requested digits; put every extra slot into low letters."""
    rng = np.random.default_rng(config["seed"] + 100001)
    province_bag = [c for c in provinces for _ in range(max(0, config["province_floor"] - real[c]))]
    n = len(province_bag)
    deficit = {c: max(0, config["letter_floor"] - real[c]) for c in letters}
    digit_targets = config["digit_targets"]
    if any(
        c not in "0123456789" or type(target) is not int or target < 0
        for c, target in digit_targets.items()
    ):
        raise ValueError("Digit targets require digit keys and nonnegative integer counts")
    digit_bag = [
        c for c, target in sorted(digit_targets.items()) for _ in range(max(0, target - real[c]))
    ]
    lengths = rng.choice(config["lengths"], size=n).tolist()
    if sum(deficit.values()) + len(digit_bag) > sum(k - 1 for k in lengths):
        raise ValueError("Province budget cannot fit mandatory digit/letter deficits")
    # Each plate requires a city letter. Water-fill the least frequent letters,
    # excluding A so synthesis preserves the exact global A count.
    city_letters = [c for c in letters if c != "A"]
    if deficit.get("A", 0):
        raise ValueError("A target conflicts with the requested letter floor")
    city_additions = waterfill([real[c] for c in city_letters], n, rng)
    cities = rng.permutation(np.repeat(city_letters, city_additions)).tolist()
    city_counts = Counter(cities)
    serial_letters = [c for c in letters for _ in range(max(0, deficit[c] - city_counts[c]))]
    slots = sum(k - 2 for k in lengths)
    mandatory = len(serial_letters) + len(digit_bag)
    if mandatory > slots:
        raise ValueError("Mandatory city letters leave insufficient digit/letter slots")
    # Once requested digits are filled, only letters compete for extra slots.
    # A is excluded so the global exact A constraint survives synthesis.
    allocated = city_counts + Counter(serial_letters)
    additions = waterfill([real[c] + allocated[c] for c in city_letters], slots - mandatory, rng)
    serial = serial_letters + digit_bag + np.repeat(city_letters, additions).tolist()
    rng.shuffle(serial)
    province_bag = rng.permutation(province_bag).tolist()
    texts, offset = [], 0
    for province, city, length in zip(province_bag, cities, lengths, strict=True):
        texts.append(province + city + "".join(serial[offset : offset + length - 2]))
        offset += length - 2
    counts = Counter("".join(texts))
    if any(counts[c] != max(0, digit_targets.get(c, real[c]) - real[c]) for c in "0123456789"):
        raise ValueError("Unexpected digit additions")
    if counts["A"]:
        raise ValueError("Synthesis unexpectedly raised A")
    if any(real[c] + counts[c] < config["letter_floor"] for c in letters):
        raise ValueError("Letter floor was not met")
    if any(real[c] + counts[c] != max(real[c], config["province_floor"]) for c in provinces):
        raise ValueError("Exact province gaps were not met")
    return texts, counts


def valid_text(text):
    return (
        len(text) in (7, 8)
        and text[0] in PROVINCES
        and text[1] in LETTERS
        and all(c in ALNUM for c in text[2:])
    )


def valid_real_text(text):
    """Keep author transcription under content rules; synthetic grammar is separate."""
    return bool(text) and not (set(text) - set(ORDINARY_VOCABULARY))


def select_real(parents, config, epoch=1, usage=None, previous=None):
    if config.get("schema") != POLICY:
        raise ValueError("Only the current joint-tail OCR policy is supported")
    return select_joint(parents, config, epoch, usage, previous, _weighted_selection)


def _weighted_selection(parents, config, epoch, usage):
    """Retain others; cap high-frequency provinces and penalize A within those pools."""
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Positive epoch required")
    seed = config["seed"] + epoch - 1
    rng = np.random.default_rng(seed)
    usage = np.zeros(len(parents), dtype=np.int64) if usage is None else np.asarray(usage)
    if usage.shape != (len(parents),) or np.any(usage < 0):
        raise ValueError("Invalid real parent usage")
    caps = config["real_province_caps"]
    fixed = [i for i, p in enumerate(parents) if p["text"][0] not in caps]
    pools = [
        np.array([i for i, p in enumerate(parents) if p["text"][0] == province], dtype=np.int64)
        for province in caps
    ]
    takes = [min(len(pool), cap) for pool, cap in zip(pools, caps.values(), strict=True)]
    ac = np.array([p["text"].count("A") for p in parents])
    keys = [-np.log(rng.random(len(pool)).clip(1e-15)) for pool in pools]
    keys = [np.log(key) + np.log1p(usage[pool]) for key, pool in zip(keys, pools, strict=True)]

    def draw(alpha):
        chosen = list(fixed)
        for pool, key, take in zip(pools, keys, takes, strict=True):
            chosen.extend(pool[np.argsort(key + alpha * ac[pool], kind="stable")[:take]])
        return sorted(map(int, chosen))

    minimum = int(ac[fixed].sum()) + sum(
        int(np.sort(ac[pool])[:take].sum()) for pool, take in zip(pools, takes, strict=True)
    )
    effective = max(config["A_target"], minimum)
    lo, hi = 0.0, 128.0
    if int(ac[draw(hi)].sum()) > effective:
        raise ValueError("Cannot meet feasible A bound with current sampling penalty")
    if int(ac[draw(0)].sum()) <= effective:
        hi = 0.0
    else:
        for _ in range(48):
            mid = (lo + hi) / 2
            if int(ac[draw(mid)].sum()) > effective:
                lo = mid
            else:
                hi = mid
    selected = draw(hi)
    return selected, dict(
        epoch=epoch,
        seed=seed,
        requested_A_target=config["A_target"],
        minimum_achievable_A=minimum,
        effective_A_upper=effective,
        actual_A=int(ac[selected].sum()),
        A_target_feasible=minimum <= config["A_target"],
        A_penalty=hi,
    )


def waterfill(counts, additions, rng):
    """Raise the least frequent classes; randomize integer ties reproducibly."""
    counts = np.asarray(counts, dtype=np.int64)
    lo, hi = int(counts.min()), int(counts.max()) + additions
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if int(np.maximum(0, mid - counts).sum()) <= additions:
            lo = mid
        else:
            hi = mid - 1
    extra = np.maximum(0, lo - counts)
    rest = additions - int(extra.sum())
    eligible = np.flatnonzero(counts + extra == lo)
    extra[rng.permutation(eligible)[:rest]] += 1
    return extra


def labels(real, config):
    """Generate only the current exact-province, letter-tail and requested-digit plan."""
    if config.get("schema") != POLICY:
        raise ValueError("Only the current joint-tail OCR policy is supported")
    return tail_labels(real, config, PROVINCES, LETTERS, waterfill)


class NativeGrids:
    def __init__(self, parents):
        self.pools = {style: [p for p in parents if p["style"] == style] for style in STYLES}
        self.eligible = {}
        if not all(self.pools.values()):
            raise ValueError("Fresh TRAIN must supply native grids for all three single-row styles")

    def sample(self, item, seed):
        if len(item["rows"]) != 1:
            raise ValueError("Only single-row OCR synthesis is supported")
        style = f"{item['color']}:single"
        rng = random.Random(seed + 8100)
        need = 4 * max(
            len(t) + sum(a == b for a, b in zip(t, t[1:], strict=False)) for t in item["rows"]
        )
        key = (style, need)
        if key not in self.eligible:
            self.eligible[key] = [
                p
                for p in self.pools[style]
                if p["dimensions"][0] >= need and p["dimensions"][1] >= 12
            ]
        eligible = self.eligible[key]
        if not eligible:
            raise ValueError(f"No native TRAIN grid fits CTC target: {style} {item['text']}")
        p = rng.choice(eligible)
        w, h = p["dimensions"]
        return (
            w,
            h,
            dict(
                reference_id=p["id"],
                reference_split="train",
                required_ctc_width=need,
                target_dimensions=[w, h],
                completed_plate_resized=False,
                glyph_template_resampling=True,
            ),
        )


def expanded_items(texts, config):
    """Five candidates per reference parent; preserve reference layout/length quotas.

    Shuffle only the serial positions within each family. Every replica preserves
    its province, city letter and character multiset with new combinations.
    Each family has equal row count across candidates, so one-per-family sampling
    preserves BOTH the original parent budget and the original OCR row budget.
    """
    rng = random.Random(config["seed"] + 200001)
    base = []
    for _ in texts:
        color, layout = rng.choice(STYLES).split(":")
        base.append((color, layout, rng.randrange(2**31)))
    result = []
    for replica in range(5):
        variant = list(texts)
        permutation = np.random.default_rng(config["seed"] + 300001 + replica)
        if replica:
            # Preserve every family's province and character multiset, so any
            # one-of-five draw has identical character frequencies.
            variant = [t[:2] + "".join(permutation.permutation(list(t[2:]))) for t in texts]
        for i, text in enumerate(variant):
            color, layout, original_seed = base[i]
            item = dict(
                text=text,
                rows=[text],
                color=color,
                template=f"ordinary-{color}-{layout}",
                approximate=True,
                synthetic_family_id=f"final-ocr-family-{i:06d}",
                synthetic_replica=replica,
            )
            seed = original_seed if replica == 0 else rng.randrange(2**31)
            result.append((item, seed))
    return result
