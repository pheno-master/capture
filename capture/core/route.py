"""Planning the order and the joint configurations of a scan before the arm
moves, so that consecutive views are close in joint space and the arm never
swings across the plant.

The route is built ring by ring, starting from the park pose:

1. Every view of the ring is solved with IK, seeded from where the arm is.
2. The ring is ordered by one joint (the base joint by default), so the arm
   sweeps around the plant in one direction instead of jumping back and forth
   or "unwinding" through the plant at a joint limit. The sweep starts at the
   end nearest the arm's current position, so ring 2 starts where ring 1
   ended (a serpentine in joint space).
3. The views are solved again in that order, each seeded from the previous
   one, so each IK solution is the one closest to the previous pose.

Solving is injected as a function, so this module runs without ROS and the
IK itself (with the plant as a collision object) lives in the ROS adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np

from .motion import roll_about_optical_axis

Joints = dict[str, float]
Solve = Callable[[np.ndarray, Mapping[str, float] | None], Joints | None]  # (T_world_cam, seed) -> joints


@dataclass(frozen=True)
class RouteStep:
    view_index: int  # index in the ring-major list of planned views (-1 for a transit move)
    ring: int
    T_world_cam: np.ndarray | None  # camera target (with the roll that worked); None if planned in joint space
    joints: Joints
    path: int = 0  # which sweep path the step belongs to
    capture: bool = True  # False: a transit move (e.g. via the park pose), no image taken


@dataclass(frozen=True)
class SweepPath:
    """One continuous sweep of the base joint with the other joints fixed."""

    ring: int
    template: Mapping[str, float]  # the other joints (radians); the sweep joint is ignored
    min_rad: float
    max_rad: float
    views: int
    # joint-space waypoints (partial: unlisted joints keep their value), no images; e.g. to cross the plant
    before: tuple[Mapping[str, float], ...] = ()
    after: tuple[Mapping[str, float], ...] = ()


@dataclass(frozen=True)
class Route:
    steps: tuple[RouteStep, ...]
    unreachable: tuple[int, ...]  # view indices without a (collision-free) IK solution
    start: Joints

    def capture_count(self) -> int:
        return sum(1 for s in self.steps if s.capture)

    def joint_ranges(self) -> dict[str, tuple[float, float]]:
        """Lowest and highest value of each joint over the route (rad), start included,
        e.g. to check how far the wrist turns the camera cable."""
        ranges: dict[str, tuple[float, float]] = {}
        for joints in [self.start, *(s.joints for s in self.steps)]:
            for j, v in joints.items():
                lo, hi = ranges.get(j, (v, v))
                ranges[j] = (min(lo, v), max(hi, v))
        return ranges

    def joint_steps(self) -> list[float]:
        """Largest single-joint change (rad) of each move, starting from `start`."""
        out, prev = [], self.start
        for s in self.steps:
            out.append(joint_distance(prev, s.joints))
            prev = s.joints
        return out


def joint_distance(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Largest absolute difference over the joints both configurations share."""
    shared = set(a) & set(b)
    return max((abs(a[k] - b[k]) for k in shared), default=0.0)


def solve_with_rolls(solve: Solve, T_world_cam: np.ndarray, seed: Mapping[str, float] | None,
                     rolls_deg: Sequence[float]) -> tuple[np.ndarray, Joints] | None:
    """First roll about the optical axis that has an IK solution."""
    for roll in rolls_deg:
        target = roll_about_optical_axis(T_world_cam, roll)
        joints = solve(target, seed)
        if joints is not None:
            return target, joints
    return None


def plan_route(rings: Sequence[Sequence[np.ndarray]], solve: Solve, start: Mapping[str, float],
               rolls_deg: Sequence[float], sweep_joint: str) -> Route:
    if sweep_joint not in start:
        raise KeyError(f"sweep joint {sweep_joint!r} is not among the start joints {sorted(start)}")
    steps: list[RouteStep] = []
    unreachable: list[int] = []
    current: Joints = dict(start)
    offset = 0
    for ring_index, ring in enumerate(rings):
        solved = []
        for k, T in enumerate(ring):
            result = solve_with_rolls(solve, T, current, rolls_deg)
            if result is None:
                unreachable.append(offset + k)
            else:
                solved.append((offset + k, *result))
        if solved:
            solved.sort(key=lambda item: item[2][sweep_joint])
            first, last = solved[0][2][sweep_joint], solved[-1][2][sweep_joint]
            if abs(last - current[sweep_joint]) < abs(first - current[sweep_joint]):
                solved.reverse()  # start the sweep at the end nearest the arm
            for view_index, target, joints in solved:
                joints = solve(target, current) or joints  # re-seed from the previous pose
                steps.append(RouteStep(view_index, ring_index, target, joints))
                current = joints
        offset += len(ring)
    return Route(tuple(steps), tuple(unreachable), dict(start))


def split_move(current: Mapping[str, float], target: Mapping[str, float],
               groups: Sequence[Sequence[str]], tolerance: float = 1e-6) -> list[Joints]:
    """The intermediate configurations for moving from `current` to `target`
    one joint group at a time, in the order of `groups` (e.g. base, then
    shoulder and elbow together, then each wrist joint). Returns the
    configurations after each group except the last changing one (that one is
    `target` itself); empty if at most one group changes. Joints in no group
    move with the last step."""
    changing = [g for g in groups if any(abs(target.get(j, current.get(j, 0.0)) - current.get(j, 0.0)) > tolerance
                                         for j in g if j in target)]
    if len(changing) < 2:
        return []
    steps, pose = [], dict(current)
    for group in changing[:-1]:
        pose = {**pose, **{j: float(target[j]) for j in group if j in target}}
        steps.append(dict(pose))
    return steps


def plan_sweep_paths(paths: Sequence[SweepPath], sweep_joint: str, start: Mapping[str, float],
                     transit: Mapping[str, float] | None = None,
                     move_groups: Sequence[Sequence[str]] | None = None) -> Route:
    """Sweeps of the base joint, one per path, in the given order.

    Within a path only the sweep joint turns, so the arm rotates rigidly about
    the base axis; with the plant centred on that axis the camera circles it
    at a constant distance. Each path starts at the end of its range nearest
    the base joint's current angle, so consecutive paths continue where the
    previous one stopped instead of swinging back. If `transit` is given (the
    park pose), the arm moves there between paths without taking images, so
    switching to a different arm configuration (e.g. the mirrored one for the
    other half of a ring) never swings the arm across the plant. A path's
    `before` and `after` waypoints are visited (without images) right before
    its first and after its last view; each lists only the joints it changes.

    With `move_groups`, every move that changes more than one group (the
    transits, and the approach to each path's first view) is split into one
    move per group, in that order, as extra steps without images. The real
    JetCobot refused some moves that changed all its joints at once, and took
    the same move one joint at a time. Moves along a path change only the
    sweep joint, so they are never split.
    """
    if not paths:
        raise ValueError("need at least one sweep path")
    if sweep_joint not in start:
        raise KeyError(f"sweep joint {sweep_joint!r} is not among the start joints {sorted(start)}")
    steps: list[RouteStep] = []
    current: Joints = dict(start)
    view_index = 0

    def go(target: Joints, ring: int, path_index: int, view: int = -1, capture: bool = False) -> Joints:
        for pose in split_move(current, target, move_groups or ()):
            steps.append(RouteStep(-1, ring, None, pose, path_index, capture=False))
        steps.append(RouteStep(view, ring, None, target, path_index, capture=capture))
        return target

    for path_index, path in enumerate(paths):
        if path.views < 1:
            raise ValueError("every path needs at least one view")
        if not path.min_rad < path.max_rad:
            raise ValueError("a sweep path needs min < max")
        if transit is not None and path_index > 0:
            current = go({**current, **transit}, path.ring, path_index)
        for waypoint in path.before:
            current = go({**current, **{k: float(v) for k, v in waypoint.items()}}, path.ring, path_index)
        if path.views > 1:
            angles = np.linspace(path.min_rad, path.max_rad, path.views)
        else:
            angles = np.array([(path.min_rad + path.max_rad) / 2])
        if abs(current[sweep_joint] - path.max_rad) < abs(current[sweep_joint] - path.min_rad):
            angles = angles[::-1]
        base = {**current, **{k: float(v) for k, v in path.template.items() if k != sweep_joint}}
        for angle in angles:
            current = go({**base, sweep_joint: float(angle)}, path.ring, path_index, view_index, capture=True)
            view_index += 1
        for waypoint in path.after:
            current = go({**current, **{k: float(v) for k, v in waypoint.items()}}, path.ring, path_index)
    return Route(tuple(steps), (), dict(start))


def plan_base_sweep(ring_templates: Sequence[Mapping[str, float]], sweep_joint: str,
                    min_rad: float, max_rad: float, views_per_ring: Sequence[int],
                    start: Mapping[str, float]) -> Route:
    """One full-range sweep per ring (one path per ring, no transit). Each
    ring starts where the previous one ended, so the direction alternates."""
    if not ring_templates:
        raise ValueError("need at least one ring template")
    if len(views_per_ring) != len(ring_templates):
        raise ValueError("views_per_ring needs one value per ring template")
    if not min_rad < max_rad:
        raise ValueError("the sweep range needs min < max")
    paths = [SweepPath(i, t, min_rad, max_rad, n) for i, (t, n) in enumerate(zip(ring_templates, views_per_ring))]
    return plan_sweep_paths(paths, sweep_joint, start)


class RouteMover:
    """Implements Mover for a planned route: moving to a view means moving to
    the joint configuration planned for it, so the motion is exactly the one
    that was checked before the scan started. Views are RouteSteps (or, for
    compatibility, their camera targets)."""

    def __init__(self, route: Route, joint_mover) -> None:
        self._steps = route.steps
        self._mover = joint_mover

    def move_camera_to(self, view) -> bool:
        if isinstance(view, RouteStep):
            return self._mover.move_joints(view.joints)
        for step in self._steps:
            if step.T_world_cam is not None and np.array_equal(step.T_world_cam, view):
                return self._mover.move_joints(step.joints)
        return False


def invalid_steps(route: Route, check: Callable[[Mapping[str, float]], tuple[bool, str]]) -> list[tuple[int, str]]:
    """(step index, reason) for every step whose joint configuration `check`
    rejects, e.g. because the arm would collide with the plant or itself."""
    out = []
    for i, step in enumerate(route.steps):
        ok, reason = check(step.joints)
        if not ok:
            out.append((i, reason))
    return out
