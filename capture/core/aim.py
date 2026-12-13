"""How well the camera is aimed for a base-sweep ring.

When only the base joint turns, the camera circles the base joint's vertical
axis. It keeps looking at the plant only if its line of sight crosses that
axis (where the plant stands). This module measures that for one camera pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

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


# --------------------------------------------------------------------------- automatic aiming

def _nelder_mead(f, x0: np.ndarray, step: float, max_evals: int) -> tuple[np.ndarray, float]:
    """Small Nelder–Mead minimiser (no SciPy needed on the robot)."""
    n = len(x0)
    simplex = [x0] + [x0 + step * np.eye(n)[i] for i in range(n)]
    values = [f(x) for x in simplex]
    evals = len(simplex)
    while evals < max_evals:
        order = np.argsort(values)
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        centroid = np.mean(simplex[:-1], axis=0)
        reflected = centroid + (centroid - simplex[-1])
        fr = f(reflected); evals += 1
        if fr < values[0]:
            expanded = centroid + 2 * (centroid - simplex[-1])
            fe = f(expanded); evals += 1
            simplex[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = reflected, fr
        else:
            contracted = centroid + 0.5 * (simplex[-1] - centroid)
            fc = f(contracted); evals += 1
            if fc < values[-1]:
                simplex[-1], values[-1] = contracted, fc
            else:  # shrink towards the best point
                simplex = [simplex[0]] + [simplex[0] + 0.5 * (x - simplex[0]) for x in simplex[1:]]
                values = [values[0]] + [f(x) for x in simplex[1:]]
                evals += n
        if max(values) - min(values) < 1e-6:
            break
    best = int(np.argmin(values))
    return simplex[best], values[best]


@dataclass(frozen=True)
class AimTarget:
    """Where the camera should be, relative to the plant centre (None = free)."""

    azimuth_deg: float | None = None
    elevation_deg: float | None = None
    distance_m: float | None = None


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def aim_cost(report: AimReport, target: AimTarget | None) -> float:
    """Degrees off target, plus how far the camera is from the target
    position (1 deg of direction or elevation, or 1 cm of distance, count as
    1 deg of aim error)."""
    cost = report.off_target_deg
    if target is not None:
        if target.azimuth_deg is not None:
            cost += _angle_diff(report.azimuth_deg, target.azimuth_deg)
        if target.elevation_deg is not None:
            cost += abs(report.elevation_deg - target.elevation_deg)
        if target.distance_m is not None:
            cost += 100.0 * abs(report.radius_m - target.distance_m)
    return cost


@dataclass(frozen=True)
class AutoAimResult:
    joints: dict[str, float]
    report: AimReport
    wrist_change_rad: float  # total change of the varied joints from the start pose


def _bounds_arrays(vary: Sequence[str], bounds) -> tuple[np.ndarray, np.ndarray]:
    """`bounds` is either one symmetric limit (rad) or {joint: (lower, upper)}."""
    if isinstance(bounds, (int, float)):
        return np.full(len(vary), -float(bounds)), np.full(len(vary), float(bounds))
    return np.array([bounds[j][0] for j in vary], float), np.array([bounds[j][1] for j in vary], float)


def _outside(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """How far x lies outside [lo, hi] (0 if inside)."""
    return float(np.sum(np.maximum(lo - x, 0) + np.maximum(x - hi, 0)))


def auto_aim(fk, start: Mapping[str, float], vary: Sequence[str], center: Sequence[float],
             bounds, evals_per_start: int | None = None,
             target: AimTarget | None = None, flips: bool = True) -> AutoAimResult | None:
    """Find positions of the `vary` joints that point the camera at `center`
    (and, with a `target`, put it at that direction, elevation and distance),
    keeping all other joints as in `start`.

    `fk(joints) -> T_world_cam | None` gives the camera pose for a joint
    configuration. The camera's roll about its own optical axis is free, so
    several wrist configurations aim equally well; the search starts from the
    start pose and from half turns of each of the last three `vary` joints
    (the wrist), within the joint limits, and returns the best result,
    preferring the smallest motion. With flips=False it searches only from the
    start pose, so the result stays in the start pose's arm configuration.
    Returns None if no candidate could be evaluated.
    """
    if evals_per_start is None:
        evals_per_start = 60 * len(vary)
    lo, hi = _bounds_arrays(vary, bounds)
    start = dict(start)
    x_start = np.array([start[j] for j in vary])

    def joints_of(x: np.ndarray) -> dict[str, float]:
        return {**start, **{j: float(v) for j, v in zip(vary, x)}}

    def cost(x: np.ndarray) -> float:
        if _outside(x, lo, hi) > 0:
            return 1e6 + _outside(x, lo, hi)  # outside the joint limits
        T = fk(joints_of(x))
        if T is None:
            return 1e6
        # aim (and position) error in degrees, plus a small preference for staying near the start
        return aim_cost(aim_report(T, center), target) + 0.5 * float(np.sum(np.abs(x - x_start)))

    offsets = (0.0, np.pi, -np.pi) if flips else (0.0,)
    wrist = min(3, len(vary))  # half turns are tried on the last three joints only
    starts = []
    for combo in np.array(np.meshgrid(*[offsets] * wrist)).T.reshape(-1, wrist):
        x0 = x_start.copy()
        x0[-wrist:] += combo
        if _outside(x0, lo, hi) == 0:
            starts.append(x0)
    if not starts:  # start pose outside the limits: begin from its nearest point inside them
        starts.append(np.clip(x_start, lo, hi))

    best = None
    for x0 in starts:
        x, value = _nelder_mead(cost, x0, step=0.2, max_evals=evals_per_start)
        if value < 1e6 and (best is None or value < best[1]):
            best = (x, value)
    if best is None:
        return None
    joints = joints_of(best[0])
    T = fk(joints)
    return AutoAimResult(joints, aim_report(T, center), float(np.sum(np.abs(best[0] - x_start))))


def global_aim(fk, start: Mapping[str, float], vary: Sequence[str], center: Sequence[float],
               bounds, target: AimTarget | None = None, samples: int = 3000,
               refine: int = 8, rng: np.random.Generator | None = None,
               progress=None) -> list[AutoAimResult]:
    """Search the whole joint range for poses that aim the camera at `center`.

    Unlike auto_aim, which refines from the start pose and from half turns of
    the wrist, this samples `samples` random configurations of the `vary`
    joints uniformly within their bounds, then refines the `refine` most
    promising ones with Nelder-Mead. It finds solutions in other arm
    configurations (elbow bent the other way, wrist flipped, ...) that a local
    search started near the given pose cannot reach.

    Returns the distinct solutions found (joints differing by more than about
    0.5 rad), best first; empty if nothing could be evaluated.
    `progress(done, total)` is called now and then during sampling.
    """
    rng = rng or np.random.default_rng(0)
    lo, hi = _bounds_arrays(vary, bounds)
    start = dict(start)
    n = len(vary)

    def joints_of(x: np.ndarray) -> dict[str, float]:
        return {**start, **{j: float(v) for j, v in zip(vary, x)}}

    def cost(x: np.ndarray) -> float:
        if _outside(x, lo, hi) > 0:
            return 1e6 + _outside(x, lo, hi)
        T = fk(joints_of(x))
        return 1e6 if T is None else aim_cost(aim_report(T, center), target)

    scored = []
    for i in range(samples):
        x = rng.uniform(lo, hi)
        scored.append((cost(x), x))
        if progress is not None and (i + 1) % 250 == 0:
            progress(i + 1, samples)
    scored.sort(key=lambda item: item[0])

    # refine the best samples that are not near each other
    seeds: list[np.ndarray] = []
    for value, x in scored:
        if value >= 1e6 or len(seeds) >= refine:
            break
        if all(np.max(np.abs(x - s)) > 0.5 for s in seeds):
            seeds.append(x)

    refined = []
    for x0 in seeds:
        x, value = _nelder_mead(cost, x0, step=0.15, max_evals=60 * n)
        if value < 1e6:
            refined.append((value, x))
    refined.sort(key=lambda item: item[0])

    results: list[AutoAimResult] = []
    x_start = np.array([start[j] for j in vary])
    for value, x in refined:
        if any(np.max(np.abs(x - np.array([r.joints[j] for j in vary]))) <= 0.5 for r in results):
            continue  # same solution found from another seed
        joints = joints_of(x)
        T = fk(joints)
        if T is not None:
            results.append(AutoAimResult(joints, aim_report(T, center), float(np.sum(np.abs(x - x_start)))))
    return results
