import numpy as np
import pytest
import torch
from demo import skeletons
from pose import normalize_frame, normalize_batch
from pipeline import PoseWindow, quantize_input
from model import PoseCNN


def test_scale_translation():
    frame = next(skeletons())
    np.testing.assert_allclose(
        normalize_frame(frame), normalize_frame(frame * 0.6 + 0.2), atol=1e-6
    )


def test_degenerate():
    assert np.isfinite(normalize_frame(np.zeros(34))).all()
    with pytest.raises(ValueError):
        normalize_frame(np.zeros(34), span=0)


def test_rolling_window():
    stream = PoseWindow()
    frames = list(skeletons())
    for frame in frames[:-1]:
        assert stream.push(frame) is None
    batch = stream.push(frames[-1])
    expected = normalize_batch(np.array(frames).reshape(1, 11, 34))
    np.testing.assert_allclose(batch, expected)
    np.testing.assert_allclose(stream.push(frames[0])[:, :-1], batch[:, 1:])
    assert stream.push(None) is None
    assert stream.push(frames[0]) is None


def test_int8():
    encoded = quantize_input([-300, -0.5, 0.5, 300], 1, 0)
    assert encoded.dtype == np.int8
    np.testing.assert_array_equal(encoded, [-128, -1, 1, 127])
    with pytest.raises(ValueError):
        quantize_input([1], 0, 0)


def test_classifier():
    model = PoseCNN()
    logits = model(torch.ones(2, 11, 34))
    assert logits.shape == (2, 6)
    torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2])).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    with pytest.raises(ValueError):
        model(torch.zeros(1, 34, 11))
