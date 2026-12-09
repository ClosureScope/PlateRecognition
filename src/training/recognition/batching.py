"""Native shape buckets: preserve every selected occurrence, reduce batch padding."""

from collections import defaultdict

PROFILE = "native-shape-buckets-v1"


def input_extent(row, task):
    width, height = row["crop_dimensions"]
    if task == "line_ocr":
        text = row.get("text", "")
        steps = len(text) + sum(a == b for a, b in zip(text, text[1:], strict=False))
        width, height = max(64, width, 4 * steps), max(16, height)
        sw, sh = 4, 64
    elif task == "plate_color":
        sw, sh = 8, 8
    else:
        raise ValueError("Unknown native crop task")
    return (width + sw - 1) // sw * sw, (height + sh - 1) // sh * sh


def shape_batches(order, rows, task, batch_size, rng):
    """Bucket globally, then merge nearby tails so only one batch is incomplete.

    Selection/repetition is decided by the caller. Bucketing only reorders the exact
    selected multiset, without changing pixels, labels, sibling inclusion or split.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Positive integer batch size required")
    groups = defaultdict(list)
    for index in order:
        w, h = input_extent(rows[index], task)
        groups[(h + 15) // 16, (w + 31) // 32].append(index)
    batches, tails = [], []
    for key in sorted(groups):
        bucket = groups[key]
        rng.shuffle(bucket)
        stop = len(bucket) // batch_size * batch_size
        batches.extend(bucket[i : i + batch_size] for i in range(0, stop, batch_size))
        tails.extend(bucket[stop:])
    tails.sort(key=lambda i: input_extent(rows[i], task)[::-1])
    batches.extend(tails[i : i + batch_size] for i in range(0, len(tails), batch_size))
    rng.shuffle(batches)
    return batches


def padding_stats(batches, rows, task):
    allocated, native, examples = 0, 0, 0
    sizes = []
    for batch in batches:
        # Dynamic OCR samplers carry (row index, epoch) for image augmentation.
        extents = [input_extent(rows[i[0] if isinstance(i, tuple) else i], task) for i in batch]
        allocated += len(batch) * max(w for w, h in extents) * max(h for w, h in extents)
        native += sum(w * h for w, h in extents)
        examples += len(batch)
        sizes.append(len(batch))
    return dict(
        profile=PROFILE,
        examples=examples,
        batches=len(batches),
        mean_physical_batch=examples / len(batches) if batches else 0,
        padded_pixels=allocated,
        individually_padded_pixels=native,
        padding_expansion=allocated / native if native else None,
        max_physical_batch=max(sizes, default=0),
    )
