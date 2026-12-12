"""Streaming pose windows and signed INT8 input conversion."""

from collections import deque
import numpy as np
from pose import normalize_frame


class PoseWindow:
    def __init__(self, frames=11):
        if frames <= 0:
            raise ValueError("frames must be positive")
        self.buffer = deque(maxlen=frames)

    def reset(self):
        self.buffer.clear()

    def push(self, keypoints):
        """Clear stale context on missing joints or a dropped detection."""
        if keypoints is None:
            self.reset()
            return None
        frame = np.asarray(keypoints, dtype=np.float32)
        if frame.shape not in [(17, 2), (34,)]:
            self.reset()
            raise ValueError("expected one COCO skeleton")
        if not np.isfinite(frame).all():
            self.reset()
            return None
        self.buffer.append(normalize_frame(frame))
        if len(self.buffer) < self.buffer.maxlen:
            return None
        return np.stack(self.buffer)[None, :, :]


def quantize_input(window, scale, zero_point):
    """Convert to signed INT8, rounding half away from zero as in C roundf."""
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if not isinstance(zero_point, (int, np.integer)) or not -128 <= zero_point <= 127:
        raise ValueError("invalid zero point")
    values = np.asarray(window, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite input")
    scaled = values / scale
    rounded = np.copysign(np.floor(np.abs(scaled) + 0.5), scaled)
    return np.clip(rounded + int(zero_point), -128, 127).astype(np.int8)
