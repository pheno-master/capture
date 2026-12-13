"""How well the camera is aimed for a base-sweep ring.

When only the base joint turns, the camera circles the base joint's vertical
axis. It keeps looking at the plant only if its line of sight crosses that
axis (where the plant stands). This module measures that for one camera pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class AimReport:
    azimuth_deg: float  # direction of the camera around the plant, seen from above (0 = +x)
    elevation_deg: float  # camera above the plant centre, as seen from the centre
    radius_m: float  # camera distance from the plant centre
    off_target_deg: float  # angle between the line of sight and the direction to the centre
    axis_miss_m: float  # closest distance between the line of sight and the vertical axis
    axis_height_m: float  # height (z) where the line of sight comes closest to the axis


def aim_report(T_world_cam: np.ndarray, center: Sequence[float]) -> AimReport:
    """`center` is the plant centre; the axis is the vertical line through it."""
    c = np.asarray(center, float)
    p = T_world_cam[:3, 3]
    d = T_world_cam[:3, 2] / np.linalg.norm(T_world_cam[:3, 2])  # optical axis (+z)
    to_c = c - p
    radius = float(np.linalg.norm(to_c))
    elevation = float(np.degrees(np.arcsin(np.clip((p[2] - c[2]) / radius, -1, 1)))) if radius > 0 else 0.0
    off = float(np.degrees(np.arccos(np.clip(d @ to_c / radius, -1, 1)))) if radius > 0 else 0.0

    # closest points between the line p + t d and the vertical axis c + s ez
    ez = np.array([0.0, 0.0, 1.0])
    w = p - c
    b = d @ ez
    denom = 1.0 - b * b
    if denom < 1e-9:  # looking straight up or down: the line is parallel to the axis
        miss = float(np.hypot(w[0], w[1]))
        height = float(p[2])
    else:
        t = (b * (w @ ez) - (w @ d)) / denom
        s = (w @ ez) + b * t
        closest_line = p + t * d
        closest_axis = c + s * ez
        miss = float(np.linalg.norm(closest_line - closest_axis))
        height = float(closest_axis[2])
    azimuth = float(np.degrees(np.arctan2(p[1] - c[1], p[0] - c[0])))
    return AimReport(azimuth, elevation, radius, off, miss, height)
