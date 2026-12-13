"""Robot-independent helpers for inverse-kinematics retries."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


def ik_seeds(joint_names: Sequence[str], attempts: int, limit_rad: float, rng: np.random.Generator,
             first: Mapping[str, float] | None = None,
             fallback: Mapping[str, float] | None = None) -> list[dict[str, float] | None]:
    """Starting configurations for repeated IK calls, in the order to try them.

    1. `first`, or None meaning "start from the robot's current state".
       Starting from a nearby configuration (the previous view of a route)
       returns the closest solution, so the arm moves as little as possible.
    2. `fallback`: a fixed configuration known to lie near the scan poses (by
       default the home pose). A local solver such as KDL only converges from
       nearby seeds, and the first seed can be far away (e.g. the park pose).
    3. Uniform random joint positions in [-limit, +limit] for the remaining
       attempts.
    """
    if attempts < 1:
        raise ValueError("need at least one IK attempt")
    seeds: list[dict[str, float] | None] = [dict(first) if first is not None else None]
    if fallback is not None and len(seeds) < attempts:
        seeds.append(dict(fallback))
    while len(seeds) < attempts:
        seeds.append({n: float(rng.uniform(-limit_rad, limit_rad)) for n in joint_names})
    return seeds


def select_joints(solution: Mapping[str, float], wanted: Sequence[str]) -> dict[str, float]:
    """Keep only the arm joints of an IK solution (it may also contain the
    gripper). Raises if a wanted joint is missing, which means the joint names
    in the config do not match the robot."""
    missing = [n for n in wanted if n not in solution]
    if missing:
        raise KeyError(f"IK solution has no joint(s) {missing}; available: {sorted(solution)}")
    return {n: float(solution[n]) for n in wanted}
