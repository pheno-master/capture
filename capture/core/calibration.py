"""Camera intrinsics from a checkerboard scan: partial grids, consistency checks and worst-view removal.

The board (25 mm squares) is larger than the image at the scan distance, so no frame sees the whole grid.
Each frame contributes the largest partial grid OpenCV can find in it. The corner labelling of a partial grid
can be mirrored between frames, which would make the board look reflected to the solver, so every grid is
brought to the same handedness first. Grids that are not a plane seen in perspective (a homography misses a
corner by 15 px or more) are wrong detections and dropped.

The model is pinhole with k1 and k2 (no tangential distortion, no k3). Views are then removed one at a time,
the worst first, until every remaining view reprojects within 1.5 px on average. On the APW calibration scan
this keeps 20 of 34 frames, with an rms of 0.31 px.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from .model import Intrinsics

SQUARE_M = 0.025
FLAGS = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_LARGER
# Partial grids (inner corners) to try, largest first.
PATTERNS = ((8, 5), (7, 5), (6, 5), (6, 4), (5, 4), (4, 4), (4, 3))
MAX_HOMOGRAPHY_ERROR_PX = 15.0
MAX_VIEW_ERROR_PX = 1.5
MODEL_FLAGS = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST


@dataclass(frozen=True)
class GridView:
    frame_id: int
    corners: np.ndarray   # (n, 2) float32, row-major over the grid
    cols: int
    rows: int

    def object_points(self, square_m: float = SQUARE_M) -> np.ndarray:
        obj = np.zeros((self.rows * self.cols, 3), np.float32)
        obj[:, :2] = np.mgrid[0:self.cols, 0:self.rows].T.reshape(-1, 2) * square_m
        return obj


@dataclass(frozen=True)
class Calibration:
    intrinsics: Intrinsics
    rms_px: float
    used: list[int]                        # frame ids in the final fit
    dropped: list[tuple[int, float]]       # (frame id, its view error when dropped), in order
    view_errors: dict[int, float]          # final rms per used view
    std_fx_fy_cx_cy: tuple[float, float, float, float]


def detect_grid(gray: np.ndarray, frame_id: int) -> GridView | None:
    """The largest partial grid in one image, or None."""
    for pattern in PATTERNS:
        ok, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, pattern, flags=FLAGS)
        if ok:
            rows, cols = meta.shape
            return GridView(frame_id, corners.reshape(-1, 2).astype(np.float32), cols, rows)
    return None


def homography_error(view: GridView) -> float:
    """Largest distance (px) between a corner and the plane-to-image homography fitted to all corners."""
    grid = np.mgrid[0:view.cols, 0:view.rows].T.reshape(-1, 2).astype(np.float32) * SQUARE_M
    H, _ = cv2.findHomography(grid, view.corners, 0)
    projected = cv2.perspectiveTransform(grid[None], H)[0]
    return float(np.sqrt(((projected - view.corners) ** 2).sum(1)).max())


def handedness(view: GridView) -> float:
    """Sign of the cross product of the two grid directions in the image."""
    c = view.corners
    dx, dy = c[1] - c[0], c[view.cols] - c[0]
    return float(np.sign(dx[0] * dy[1] - dx[1] * dy[0]))


def normalized(view: GridView) -> GridView:
    """The same grid, with its rows reversed if needed so that every view has positive handedness."""
    if handedness(view) >= 0:
        return view
    corners = view.corners.reshape(view.rows, view.cols, 2)[::-1].reshape(-1, 2).copy()
    return GridView(view.frame_id, corners, view.cols, view.rows)


def usable_views(views: Sequence[GridView]) -> list[GridView]:
    return [normalized(v) for v in views if homography_error(v) < MAX_HOMOGRAPHY_ERROR_PX]


def calibrate(views: Sequence[GridView], image_size: tuple[int, int],
              max_view_error_px: float = MAX_VIEW_ERROR_PX) -> Calibration:
    """Fit k1 k2 intrinsics, dropping the worst view until all are within max_view_error_px.
    image_size is (width, height)."""
    width, height = image_size
    K0 = np.array([[900.0, 0, (width - 1) / 2], [0, 900.0, (height - 1) / 2], [0, 0, 1]])
    keep = list(views)
    dropped: list[tuple[int, float]] = []
    while True:
        if len(keep) < 3:
            raise ValueError("fewer than 3 usable checkerboard views")
        rms, K, d, _, _, std, _, per_view = cv2.calibrateCameraExtended(
            [v.object_points() for v in keep], [v.corners for v in keep], image_size, K0.copy(), None,
            flags=MODEL_FLAGS)
        per_view = per_view.ravel()
        worst = int(per_view.argmax())
        if per_view[worst] < max_view_error_px:
            break
        dropped.append((keep[worst].frame_id, float(per_view[worst])))
        keep.pop(worst)

    distortion = np.zeros(5)
    distortion[:2] = d.ravel()[:2]
    intrinsics = Intrinsics(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                            width=width, height=height, distortion=tuple(float(v) for v in distortion))
    return Calibration(intrinsics, float(rms), [v.frame_id for v in keep], dropped,
                       {v.frame_id: float(e) for v, e in zip(keep, per_view)},
                       tuple(float(s) for s in std.ravel()[:4]))


def rounded(intrinsics: Intrinsics) -> Intrinsics:
    """Intrinsics as stored in intrinsics_calibrated.json: 0.01 px and 4 decimals of distortion,
    well below the calibration uncertainty."""
    return Intrinsics(fx=round(intrinsics.fx, 2), fy=round(intrinsics.fy, 2), cx=round(intrinsics.cx, 2),
                      cy=round(intrinsics.cy, 2), width=intrinsics.width, height=intrinsics.height,
                      distortion=tuple(round(v, 4) for v in intrinsics.distortion))
