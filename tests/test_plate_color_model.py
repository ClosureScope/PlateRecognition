"""Native RGB fidelity, color retention, masking and independent supervised mechanics."""

import io

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from plate_recognition.recognition.color.inputs import collate_rgb  # noqa: E402
from plate_recognition.recognition.color.model import (  # noqa: E402
    CLASSES,
    PlateColorCNN,
    masked_color_statistics,
    valid_mask,
)
from plate_recognition.recognition.color.prediction import decode_color_logits  # noqa: E402


@pytest.fixture
def model():
    torch.set_num_threads(2)
    torch.manual_seed(2607)
    return PlateColorCNN()


def test_native_rgb_fidelity_and_no_clamp(model):
    rng = np.random.default_rng(1)
    crop = rng.integers(0, 256, (261, 1031, 3), dtype=np.uint8)
    batch = collate_rgb([crop])
    assert batch.images.shape == (1, 3, 264, 1032)
    assert batch.sizes.tolist() == [[1031, 261]]
    restored = ((batch.images[0, :, :261, :1031] + 1) * 127.5).round().byte()
    np.testing.assert_array_equal(restored.permute(1, 2, 0), crop)
    assert batch.dimensions[0]["valid_content_dimensions"] == [1031, 261]
    assert batch.dimensions[0]["input_resize"] is False
    assert sum(p.numel() for p in model.parameters()) < 10000
    model.eval()
    with torch.inference_mode():
        assert model.classes == ("blue", "green", "yellow")
        assert model(batch.images, batch.sizes).shape == (1, 3)


def test_absolute_white_black_and_rgb_order_preserved():
    crops = [np.full((11, 25, 3), v, dtype=np.uint8) for v in [0, 255]]
    crops.append(np.broadcast_to(np.array([0, 0, 255], dtype=np.uint8), (17, 23, 3)))
    batch = collate_rgb(crops)
    stats = masked_color_statistics(batch.images, valid_mask(batch.sizes, *batch.images.shape[2:]))
    torch.testing.assert_close(stats[0, :3], torch.tensor([-1.0, -1.0, -1.0]))
    torch.testing.assert_close(stats[1, :3], torch.tensor([1.0, 1.0, 1.0]))
    torch.testing.assert_close(stats[2, :3], torch.tensor([-1.0, -1.0, 1.0]))


def test_padding_and_poison_do_not_change_prediction(model):
    model.eval()
    crop = np.random.default_rng(2).integers(0, 256, (23, 57, 3), dtype=np.uint8)
    alone = collate_rgb([crop])
    mixed = collate_rgb([crop, np.full((113, 257, 3), 200, dtype=np.uint8)])
    mixed.images[0, :, 23:, :] = float("nan")
    mixed.images[0, :, :, 57:] = 900
    with torch.inference_mode():
        torch.testing.assert_close(
            model(alone.images, alone.sizes)[0],
            model(mixed.images, mixed.sizes)[0],
            atol=2e-5,
            rtol=2e-5,
        )


def test_supervised_gradients_and_checkpoint_roundtrip(model):
    batch = collate_rgb(
        [
            np.full((13, 39, 3), c, dtype=np.uint8)
            for c in [(20, 50, 170), (75, 190, 90), (235, 190, 20)]
        ]
    )
    logits = model(batch.images, batch.sizes)
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(3))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = PlateColorCNN()
    restored.load_state_dict(torch.load(buffer, weights_only=True), strict=True)
    model.eval()
    restored.eval()
    with torch.inference_mode():
        torch.testing.assert_close(
            model(batch.images, batch.sizes), restored(batch.images, batch.sizes)
        )


def test_class_order_and_abstention():
    result = decode_color_logits(torch.eye(3) * 15, minimum_confidence=0.9)
    assert tuple(r.color for r in result) == CLASSES
    assert all(not r.calibrated for r in result)
    uncertain = decode_color_logits(torch.zeros(1, 3), minimum_confidence=0.2)
    assert uncertain[0].color == "unknown"
    for logits in [
        torch.tensor([[float("nan")] * 3]),
        torch.zeros(1, 2),
        torch.zeros(0, 3),
        torch.zeros(1, 4),
    ]:
        with pytest.raises(ValueError):
            decode_color_logits(logits, minimum_confidence=0.9)
    with pytest.raises(ValueError):
        decode_color_logits(torch.zeros(1, 3), minimum_confidence=0.1)


def test_invalid_inputs_fail(model):
    for crops in [[], [np.zeros((8, 8), dtype=np.uint8)], [np.zeros((8, 8, 3), dtype=np.float32)]]:
        with pytest.raises(ValueError):
            collate_rgb(crops)
    for sizes in [torch.tensor([[0, 5]]), torch.tensor([[9, 5]]), torch.tensor([[8.0, 5.0]])]:
        with pytest.raises(ValueError):
            model(torch.zeros(1, 3, 8, 8), sizes)
