"""Independent check of camera poses: the taped-down checkerboard plane, seen from every frame, must agree.

Each frame that sees part of the board gives the board plane in that camera,
at metric scale from the known square size. Mapped to the world with the
frame's pose, all frames of all scans must give the same plane. Only the plane
is used, so the corner labelling of a partial board does not matter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np

from .dataset_reader import Dataset
from .model import FrameRecord, Intrinsics

FLAGS = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_LARGER
# Partial grids to try, largest first. No square grids: their labelling is ambiguous by 90 degrees.
PATTERNS = ((8, 5), (7, 5), (6, 5), (6, 4), (5, 4), (5, 3), (4, 3))
MAX_PNP_ERROR_PX = 3.0


@dataclass(frozen=True)
class BoardObservation:
    label: str           # which scan or pose set the frame belongs to
    frame_id: int
    normal: np.ndarray   # board normal in the world, pointing up
    point: np.ndarray    # a point on the board in the world [m]


@dataclass(frozen=True)
class BoardSummary:
    frames: int
    tilt_median_deg: float
    tilt_max_deg: float
    height_range_mm: float
    height_std_mm: float
    height_median_m: float
    normal_from_vertical_deg: float


def board_in_camera(gray: np.ndarray, intrinsics: Intrinsics,
                    square_m: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Board normal and centre in camera coordinates from a partial grid, or None."""
    K = np.array([[intrinsics.fx, 0, intrinsics.cx], [0, intrinsics.fy, intrinsics.cy], [0, 0, 1.0]])
    dist = np.array(intrinsics.distortion, float)
    for pattern in PATTERNS:
        ok, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, pattern, flags=FLAGS)
        if not ok:
            continue
        rows, cols = meta.shape
        if rows == cols:
            continue
        obj = np.zeros((rows * cols, 3), np.float32)
        obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
        ok, rvec, tvec = cv2.solvePnP(obj, corners, K, dist)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        err = np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - corners.reshape(-1, 2)) ** 2, 1)))
        if err > MAX_PNP_ERROR_PX:
            continue
        R, _ = cv2.Rodrigues(rvec)
        return R[:, 2], R @ obj.mean(0) + tvec.ravel()
    return None


def observe_board(dataset: Dataset, frames: Sequence[FrameRecord], intrinsics: Intrinsics,
                  square_m: float, label: str) -> list[BoardObservation]:
    """Board plane in the world for every frame of the scan that sees it, using the given poses."""
    out = []
    for frame in frames:
        gray = cv2.imread(str(dataset.image_path(frame)), cv2.IMREAD_GRAYSCALE)
        found = None if gray is None else board_in_camera(gray, intrinsics, square_m)
        if found is None:
            continue
        n_cam, p_cam = found
        T = np.asarray(frame.T_world_cam)
        n = T[:3, :3] @ n_cam
        out.append(BoardObservation(label, frame.id, -n if n[2] < 0 else n, T[:3, :3] @ p_cam + T[:3, 3]))
    return out


def summarize(observations: Iterable[BoardObservation]) -> BoardSummary:
    obs = list(observations)
    if not obs:
        raise ValueError("the board was not found in any frame")
    normals = np.array([o.normal for o in obs])
    mean_n = normals.mean(0)
    mean_n /= np.linalg.norm(mean_n)
    tilt = np.degrees(np.arccos(np.clip(normals @ mean_n, -1, 1)))
    height = np.array([o.point for o in obs]) @ mean_n
    return BoardSummary(len(obs), float(np.median(tilt)), float(tilt.max()),
                        float(1000 * np.ptp(height)), float(1000 * height.std()), float(np.median(height)),
                        float(np.degrees(np.arccos(np.clip(mean_n[2], -1, 1)))))
