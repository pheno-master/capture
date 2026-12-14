"""Turning base-sweep paths written in plant terms into joint values.

A path in the config can say *what* it should do instead of only giving raw
joint values:

- `aim`: the camera should see the plant from this elevation and distance.
  The joint template is then only a starting point, refined with forward
  kinematics (staying in the same arm configuration).
- `azimuth_deg`: the directions around the plant the path should cover.
  The base joint's range is then worked out from where the template points
  the camera, so the two half-rings of a ring join up all the way round.

Forward kinematics is injected (`fk(joints) -> T_world_cam | None`), so this
module runs without ROS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from .aim import AimReport, AimTarget, AutoAimResult, aim_report, auto_aim, global_aim
from .config import SweepPathSettings
from .limits import narrow_bounds
from .route import SweepPath

Fk = Callable[[Mapping[str, float]], "np.ndarray | None"]

# Every path's pose (aimed or given) must look at the plant this well. The axis miss is usually the
# limit that matters: a line of sight passing more than 25 mm beside the plant axis gives images too
# off-centre to be usable. (At 0.25 m, 25 mm is about 5.7 deg, so it is stricter than the angle.)
MAX_OFF_TARGET_DEG = 10.0
MAX_AXIS_MISS_M = 0.025  # how close the line of sight must pass the plant axis
MAX_POSITION_ERROR = 3.0  # degrees of elevation (or cm of distance) from the requested position
# Paths marked gap_fill (side B filling the gap side A's sweeps leave) cannot aim within the limits
# above: pymycobot stops the wrist at 165 deg, so side B points about 10-14 deg beside the plant and
# misses its axis by 30-58 mm depending on elevation and distance (less when lower and closer).
# Their views are allowed this much and marked as off-centre in the scan data.
MAX_OFF_TARGET_GAP_DEG = 15.0
MAX_AXIS_MISS_GAP_M = 0.050


@dataclass(frozen=True)
class ResolvedPath:
    path: SweepPath
    report: AimReport  # aim of the template at sweep joint = 0
    aimed: bool  # the template was refined to meet `aim`


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def sweep_range_for_azimuths(fk: Fk, template: Mapping[str, float], sweep_joint: str, center: Sequence[float],
                             azimuth_lo_deg: float, azimuth_hi_deg: float) -> tuple[float, float]:
    """Base-joint range (rad) over which the camera covers the plant directions
    azimuth_lo..azimuth_hi (deg, counter-clockwise seen from above). Turning
    the base joint turns the camera rigidly about the plant axis, so the
    direction changes one-to-one with the joint; which way round is measured
    with forward kinematics (it depends on how the arm is mounted)."""
    if not azimuth_lo_deg < azimuth_hi_deg or azimuth_hi_deg - azimuth_lo_deg >= 360:
        raise ValueError("azimuth_deg needs lo < hi, less than 360 deg apart")
    probe = 0.3
    T0 = fk({**template, sweep_joint: 0.0})
    T1 = fk({**template, sweep_joint: probe})
    if T0 is None or T1 is None:
        raise RuntimeError("forward kinematics failed for a sweep path template")
    az0 = aim_report(T0, center).azimuth_deg
    turn = _wrap_deg(aim_report(T1, center).azimuth_deg - az0)
    if abs(abs(turn) - np.degrees(probe)) > 2.0:
        raise RuntimeError(f"turning {sweep_joint} by {np.degrees(probe):.1f} deg moved the camera "
                           f"{turn:+.1f} deg around the plant: is views.center on the base joint's axis?")
    sign = 1.0 if turn > 0 else -1.0
    mid = (azimuth_lo_deg + azimuth_hi_deg) / 2
    half = (azimuth_hi_deg - azimuth_lo_deg) / 2
    centre = sign * _wrap_deg(mid - az0)
    return float(np.radians(centre - half)), float(np.radians(centre + half))


def aim_shortfall(r: AimReport, elevation_deg: float | None, distance_m: float | None,
                  gap_fill: bool = False) -> str | None:
    """Why an aimed pose is not good enough, or None if it is. Gap-filling
    paths have their own, looser aiming limits."""
    max_off, max_miss = (MAX_OFF_TARGET_GAP_DEG, MAX_AXIS_MISS_GAP_M) if gap_fill else (MAX_OFF_TARGET_DEG,
                                                                                        MAX_AXIS_MISS_M)
    position_error = max(abs(r.elevation_deg - elevation_deg) if elevation_deg is not None else 0.0,
                         100 * abs(r.radius_m - distance_m) if distance_m is not None else 0.0)
    if r.off_target_deg > max_off or r.axis_miss_m > max_miss or position_error > MAX_POSITION_ERROR:
        return (f"elevation {r.elevation_deg:.1f} deg, distance {r.radius_m:.3f} m, {r.off_target_deg:.1f} deg "
                f"off target, axis miss {1000 * r.axis_miss_m:.0f} mm")
    return None


def _nearest(results: Sequence[AutoAimResult], template: Mapping[str, float], vary: Sequence[str]) -> AutoAimResult:
    return min(results, key=lambda r: max(abs(r.joints[j] - template[j]) for j in vary))


def same_bend_bounds(bounds: Mapping[str, tuple[float, float]], start: Mapping[str, float],
                     keep_bend: Sequence[str]) -> dict[str, tuple[float, float]]:
    """`bounds` with each `keep_bend` joint limited to the side of 0 its start
    value is on, so a search never flips that joint (e.g. the elbow) over."""
    side = {j: ((-np.inf, 0.0) if start[j] < 0 else (0.0, np.inf)) for j in keep_bend if j in start and j in bounds}
    return narrow_bounds(bounds, side)


def resolve_sweep_path(p: SweepPathSettings, fk: Fk, center: Sequence[float], sweep_joint: str,
                       bounds: Mapping[str, tuple[float, float]], global_samples: int = 2000,
                       log: Callable[[str], None] = lambda _msg: None, progress=None,
                       keep_bend: Sequence[str] = (),
                       valid: Callable[[Mapping[str, float]], tuple[bool, str]] | None = None) -> ResolvedPath:
    """The SweepPath for one config entry, with `aim` and `azimuth_deg` applied.

    The aim is first searched near the template (same arm configuration). If
    that falls short, e.g. because a joint reaches its limit, the whole joint
    range is searched (`global_samples` random poses; 0 = never) and of the
    poses that are good enough the one closest to the template is taken; it
    may bend the arm differently, but keeps the `keep_bend` joints on the side
    of 0 the template has them. With `valid` (e.g. a collision check against
    the plant cylinder), poses it rejects are not used either; the check is
    made at sweep joint = 0, which is enough when the plant stands on the
    sweep joint's axis (turning that joint then never changes a collision).
    Raises ValueError if no pose is good enough
    or the base joint's range exceeds its limits."""
    template = {sweep_joint: 0.0, **{k: float(v) for k, v in p.joints.items() if k != sweep_joint}}
    T = fk(template)
    if T is None:
        raise RuntimeError(f"forward kinematics failed for the ring {p.ring} path template")
    report = aim_report(T, center)
    aimed = p.aim.elevation_deg is not None or p.aim.distance_m is not None
    if not aimed:
        short = aim_shortfall(report, None, None, p.gap_fill)
        if short:
            max_off, max_miss = ((MAX_OFF_TARGET_GAP_DEG, MAX_AXIS_MISS_GAP_M) if p.gap_fill
                                 else (MAX_OFF_TARGET_DEG, MAX_AXIS_MISS_M))
            raise ValueError(f"ring {p.ring} (joints as given) does not look at the plant well enough: {short} "
                             f"(allowed: {max_off:.0f} deg off target, axis miss {1000 * max_miss:.0f} mm)")
    if aimed:
        target = AimTarget(report.azimuth_deg, p.aim.elevation_deg, p.aim.distance_m)
        vary = [j for j in p.joints if j != sweep_joint]
        search = same_bend_bounds(bounds, template, keep_bend)

        def shortfall(r: AutoAimResult) -> str | None:
            short = aim_shortfall(r.report, p.aim.elevation_deg, p.aim.distance_m, p.gap_fill)
            if short is None and valid is not None:
                ok, why = valid({**r.joints, sweep_joint: 0.0})
                short = None if ok else why
            return short

        result = auto_aim(fk, template, vary, center, search, target=target, flips=False,
                          evals_per_start=120 * len(vary))
        short = "no pose could be evaluated" if result is None else shortfall(result)
        if short and global_samples > 0:
            log(f"ring {p.ring}: near the template: {short}; searching the whole joint range ...")
            found = global_aim(fk, template, vary, center, search, target=target, samples=global_samples,
                               progress=progress)
            good = [r for r in found if shortfall(r) is None]
            if good:
                result, short = _nearest(good, template, vary), None
            elif found:
                short = shortfall(found[0])
        if short:
            raise ValueError(f"ring {p.ring}: no usable pose, the best one: {short}; lower the elevation or "
                             f"change the distance for this ring")
        template, report = {**result.joints, sweep_joint: 0.0}, result.report
    if p.azimuth_deg:
        lo, hi = sweep_range_for_azimuths(fk, template, sweep_joint, center, *p.azimuth_deg)
    else:
        lo, hi = float(np.radians(p.min_deg)), float(np.radians(p.max_deg))
    if sweep_joint in bounds:
        blo, bhi = bounds[sweep_joint]
        if lo < blo or hi > bhi:
            raise ValueError(f"ring {p.ring}: {sweep_joint} would need {np.degrees(lo):.0f}..{np.degrees(hi):.0f} deg, "
                             f"beyond its limits {np.degrees(blo):.0f}..{np.degrees(bhi):.0f} deg")
    others = {k: v for k, v in template.items() if k != sweep_joint}
    return ResolvedPath(SweepPath(p.ring, others, lo, hi, p.views, p.before, p.after), report, aimed)


def needs_kinematics(paths: Sequence[SweepPathSettings]) -> bool:
    return any(p.azimuth_deg or p.aim.elevation_deg is not None or p.aim.distance_m is not None for p in paths)
