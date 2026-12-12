"""Scale and center COCO keypoints using paired shoulders and hips."""

from __future__ import annotations

import numpy as np

# COCO-17 关键点顺序（与训练 CSV 表头一致）
KEYPOINT_NAMES = [
    "Nose",
    "LeftEye",
    "RightEye",
    "LeftEar",
    "RightEar",
    "LeftShoulder",
    "RightShoulder",
    "LeftElbow",
    "RightElbow",
    "LeftWrist",
    "RightWrist",
    "LeftHip",
    "RightHip",
    "LeftKnee",
    "RightKnee",
    "LeftAnkle",
    "RightAnkle",
]
IDX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

LEFT_SHOULDER = IDX["LeftShoulder"]
RIGHT_SHOULDER = IDX["RightShoulder"]
LEFT_HIP = IDX["LeftHip"]
RIGHT_HIP = IDX["RightHip"]

# 归一化后允许的姿态范围：±REFERENCE_SPAN 个躯干长度映射到 [0, 1]
REFERENCE_SPAN = 1.5
MIN_TORSO_LENGTH = 1e-3


def compute_torso_length(frame: np.ndarray) -> float:
    """单帧躯干长度：左右肩-胯距离的均值。

    frame: (17, 2) 或 (34,)，坐标为单位归一化或像素均可（只要同一坐标系）。
    """
    kp = np.asarray(frame, dtype=np.float64).reshape(17, 2)
    left = np.linalg.norm(kp[LEFT_SHOULDER] - kp[LEFT_HIP])
    right = np.linalg.norm(kp[RIGHT_SHOULDER] - kp[RIGHT_HIP])
    length = (left + right) / 2.0
    return float(length) if length > MIN_TORSO_LENGTH else 0.0


def torso_center(frame: np.ndarray) -> np.ndarray:
    """躯干中心：四个肩/胯关键点的均值，比单点更稳。"""
    kp = np.asarray(frame, dtype=np.float64).reshape(17, 2)
    idx = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]
    return kp[idx].mean(axis=0)


def normalize_frame(frame: np.ndarray, span: float = REFERENCE_SPAN) -> np.ndarray:
    """归一化单帧 17 点。返回 (34,) 且落在 [0, 1]。

    躯干长度估计失败（关键点缺失/重合）时退化为原始坐标，避免产生 NaN。
    """
    kp = np.asarray(frame, dtype=np.float64).reshape(17, 2)
    if not np.isfinite(kp).all() or not np.isfinite(span) or span <= 0:
        raise ValueError("expected finite keypoints and positive span")
    length = compute_torso_length(kp)
    if length == 0.0:
        return np.clip(kp, 0, 1).reshape(34).astype(np.float32)

    center = torso_center(kp)
    scaled = (kp - center) / (2.0 * span * length) + 0.5
    return np.clip(scaled, 0.0, 1.0).reshape(34).astype(np.float32)


def normalize_sequence(
    sequence: np.ndarray, span: float = REFERENCE_SPAN
) -> np.ndarray:
    """归一化一个滑窗序列。

    sequence: (T, 34) 或 (T, 17, 2)；返回 (T, 34) float32。
    """
    seq = np.asarray(sequence, dtype=np.float64)
    if seq.ndim == 3:
        seq = seq.reshape(seq.shape[0], 34)
    out = np.empty((seq.shape[0], 34), dtype=np.float32)
    for t in range(seq.shape[0]):
        out[t] = normalize_frame(seq[t], span=span)
    return out


def normalize_batch(sequences: np.ndarray, span: float = REFERENCE_SPAN) -> np.ndarray:
    """归一化整批 (N, T, 34)。"""
    arr = np.asarray(sequences, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 34:
        raise ValueError(f"期望 (N, T, 34)，实际 {arr.shape}")
    out = np.empty(arr.shape, dtype=np.float32)
    for i in range(arr.shape[0]):
        out[i] = normalize_sequence(arr[i], span=span)
    return out
