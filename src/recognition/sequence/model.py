"""Greedy CTC decoding retained from the evaluated OCR implementation."""


def decode(log_probs, lengths, vocabulary):
    indices = log_probs.detach().argmax(dim=-1).cpu().transpose(0, 1).tolist()
    result = []
    for row, length in zip(indices, lengths.tolist(), strict=True):
        previous, text = None, []
        for token in row[:length]:
            if token != 0 and token != previous:
                text.append(vocabulary[token - 1])
            previous = token
        result.append("".join(text))
    return result


def edit_distance(a, b):
    costs = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        updated = [i]
        for j, y in enumerate(b, 1):
            updated.append(min(costs[j] + 1, updated[-1] + 1, costs[j - 1] + (x != y)))
        costs = updated
    return costs[-1]
