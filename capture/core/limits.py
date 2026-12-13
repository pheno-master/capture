"""Joint limits from the robot model (URDF), with optional overrides."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Mapping, Sequence

Bounds = dict[str, tuple[float, float]]


def urdf_joint_limits(urdf_xml: str) -> Bounds:
    """(lower, upper) in radians for every revolute or prismatic joint with a
    <limit> element. Continuous and fixed joints are left out."""
    root = ET.fromstring(urdf_xml)
    limits: Bounds = {}
    for joint in root.iter("joint"):
        limit = joint.find("limit")
        if joint.get("type") in ("revolute", "prismatic") and limit is not None:
            limits[joint.get("name")] = (float(limit.get("lower", 0.0)), float(limit.get("upper", 0.0)))
    return limits


def search_bounds(joints: Sequence[str], model: Mapping[str, tuple[float, float]],
                  overrides: Mapping[str, Sequence[float]], fallback: float, margin: float = 0.02) -> Bounds:
    """Bounds to search within for each joint: an override from the config if
    given (e.g. a servo that cannot reach the model's limit), otherwise the
    robot model's limit shrunk by `margin`, otherwise +-fallback."""
    bounds: Bounds = {}
    for j in joints:
        if j in overrides:
            lo, hi = (float(v) for v in overrides[j])
        elif j in model:
            lo, hi = model[j][0] + margin, model[j][1] - margin
        else:
            lo, hi = -fallback, fallback
        if not lo < hi:
            raise ValueError(f"empty joint range for {j}: [{lo}, {hi}]")
        bounds[j] = (lo, hi)
    return bounds
