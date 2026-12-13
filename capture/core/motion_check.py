"""Did the real arm move? MoveIt only simulates the JetCobot and a driver copies
the simulated joints to the servos, so a move the servo firmware drops still
counts as done. The camera sees the truth: after the arm turns to the next
view, the image must change. This compares two images cheaply (block means of
a grey image), so a camera that stood still is recognised."""

from __future__ import annotations

from typing import Mapping

import numpy as np


def image_change(a: np.ndarray, b: np.ndarray, blocks: tuple[int, int] = (48, 64)) -> float:
    """Mean absolute difference (0-255) between two images, each reduced to
    `blocks` (rows, cols) grey block means, so sensor noise averages out."""
    return float(np.mean(np.abs(_block_means(a, blocks) - _block_means(b, blocks))))


def _block_means(image: np.ndarray, blocks: tuple[int, int]) -> np.ndarray:
    grey = image.astype(np.float32)
    if grey.ndim == 3:
        grey = grey.mean(axis=2)
    rows, cols = blocks
    h, w = grey.shape
    rows, cols = min(rows, h), min(cols, w)
    grey = grey[: h - h % rows, : w - w % cols]
    return grey.reshape(rows, grey.shape[0] // rows, cols, grey.shape[1] // cols).mean(axis=(1, 3))


def joint_move(a: Mapping[str, float] | None, b: Mapping[str, float] | None) -> float:
    """Largest change of a joint both configurations have (rad); 0 if either is unknown."""
    if not a or not b:
        return 0.0
    return max((abs(a[k] - b[k]) for k in set(a) & set(b)), default=0.0)
