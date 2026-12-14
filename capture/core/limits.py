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


def narrow_bounds(bounds: Mapping[str, tuple[float, float]],
                  limits: Mapping[str, Sequence[float]]) -> Bounds:
    """`bounds` with each joint in `limits` restricted further to [lo, hi]
    (e.g. keep the elbow bent one way); raises if nothing is left."""
    out: Bounds = dict(bounds)
    for j, (lo, hi) in ((j, tuple(float(v) for v in r)) for j, r in limits.items()):
        olo, ohi = out.get(j, (lo, hi))
        nlo, nhi = max(lo, olo), min(hi, ohi)
        if not nlo < nhi:
            raise ValueError(f"limits for {j} [{lo}, {hi}] leave nothing within its range [{olo}, {ohi}]")
        out[j] = (nlo, nhi)
    return out


# Joint values are checked against the hard limits at two decimals: 1.5038 counts as 1.50 and is
# allowed, 1.5050 counts as 1.51 and is not (the servos settle a few thousandths past a target).
LIMIT_DECIMALS = 2


def within(value: float, lo: float, hi: float, decimals: int = LIMIT_DECIMALS) -> bool:
    """`value` rounded to `decimals` lies in [lo, hi] (rounded the same way)."""
    v = round(value, decimals)
    return round(lo, decimals) <= v <= round(hi, decimals)


def limit_violations(steps: Sequence[Mapping[str, float]], bounds: Mapping[str, tuple[float, float]],
                     start: Mapping[str, float] | None = None) -> list[tuple[int, str, float]]:
    """(step index, joint, value) for every joint value outside its bounds, at two decimals.
    A servo drops a whole command that has one joint out of range, so the
    real arm then stays where it is while the planner thinks it moved.
    Values equal to `start` (where the arm already is, e.g. a joint that a
    split move has not turned yet) are not new targets and are not judged."""
    out = []
    for i, joints in enumerate(steps):
        for j, v in joints.items():
            if start is not None and j in start and abs(v - start[j]) <= 1e-9:
                continue
            if j in bounds and not within(v, *bounds[j]):
                out.append((i, j, float(v)))
    return out
