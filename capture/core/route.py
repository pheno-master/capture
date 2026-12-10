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
    view_index: int  # index in the ring-major list of planned views
    ring: int
    T_world_cam: np.ndarray  # camera target actually used (with the roll that worked)
    joints: Joints


@dataclass(frozen=True)
class Route:
    steps: tuple[RouteStep, ...]
    unreachable: tuple[int, ...]  # view indices without a (collision-free) IK solution
    start: Joints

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


class RouteMover:
    """Implements Mover for a planned route: moving to a camera target means
    moving to the joint configuration planned for it, so the motion is exactly
    the one that was checked before the scan started."""

    def __init__(self, route: Route, joint_mover) -> None:
        self._targets = [(s.T_world_cam, s.joints) for s in route.steps]
        self._mover = joint_mover

    def move_camera_to(self, T_world_cam: np.ndarray) -> bool:
        for target, joints in self._targets:
            if np.array_equal(target, T_world_cam):
                return self._mover.move_joints(joints)
        return False
