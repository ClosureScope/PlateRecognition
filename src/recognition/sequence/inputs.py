"""Native tensors and padding; targets remain optional empty tensors at inference."""

import torch


def collate_native(items):
    width = max(64, max(item[0].shape[2] for item in items))
    height = max(16, max(item[0].shape[1] for item in items))
    width, height = (width + 3) // 4 * 4, (height + 63) // 64 * 64
    images = torch.zeros(len(items), 3, height, width)
    sizes, rows, targets, target_lengths = [], [], [], []
    for i, (values, target, row) in enumerate(items):
        _, h, w = values.shape
        images[i, :, :h, :w] = values
        sizes.append([max(64, w), h])
        targets.append(target)
        target_lengths.append(len(target))
        rows.append(
            {
                **row,
                "valid_content_dimensions": [w, h],
                "model_input_dimensions": [width, height],
                "ctc_extent_dimensions": [max(64, w), h],
            }
        )
    return images, torch.tensor(sizes), torch.cat(targets), torch.tensor(target_lengths), rows
