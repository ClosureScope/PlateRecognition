"""Latest YOLO validation output conversion, unchanged from the native trainer."""

import torch


def prediction_arrays(predictions):
    """One bounded device-to-host copy per batch, preserving every prediction bit."""
    if not predictions:
        return []
    sizes = [len(p["conf"]) for p in predictions]
    packed = (
        torch.cat(
            [
                torch.cat((p["bboxes"], p["keypoints"].flatten(1), p["conf"][:, None]), dim=1)
                for p in predictions
            ],
            dim=0,
        )
        .detach()
        .cpu()
        .numpy()
    )
    arrays, start = [], 0
    for size in sizes:
        rows = packed[start : start + size]
        arrays.append((rows[:, :4], rows[:, 4:-1].reshape(size, 4, 3), rows[:, -1]))
        start += size
    return arrays
