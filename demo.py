"""Synthetic skeleton pipeline. No person, recording or trained weights needed."""

import numpy as np
import torch
from pipeline import PoseWindow, quantize_input
from model import PoseCNN


def skeletons():
    skeleton = np.full((17, 2), 0.5, dtype=np.float32)
    skeleton[[5, 6, 11, 12]] = [[0.4, 0.3], [0.6, 0.3], [0.42, 0.7], [0.58, 0.7]]
    for y in np.linspace(0.65, 0.25, 11):
        frame = skeleton.copy()
        frame[9] = [0.24, y]
        yield frame


if __name__ == "__main__":
    torch.manual_seed(1)
    stream = PoseWindow()
    for frame in skeletons():
        window = stream.push(frame)
    packed = quantize_input(window, 1 / 255, -128)
    with torch.no_grad():
        logits = PoseCNN().eval()(torch.from_numpy(window))
    print(
        f"Window {window.shape} | INT8 {packed.nbytes} bytes | logits {tuple(logits.shape)}"
    )
