import numpy as np
import pytest

from capture.core.ik import ik_seeds
from capture.core.route import RouteMover, joint_distance, plan_route
from capture.core.views import HemisphereSpec, hemisphere_rings

CENTER = np.array([0.0, 0.0, -0.5])


class FakeIk:
    """j1 follows the camera's direction around the plant, j2 its height.
    Views with azimuth inside `blocked_deg` have no solution (unreachable).
    Records the seed of every call."""

    def __init__(self, blocked_deg=None):
        self.blocked = blocked_deg
        self.seeds = []

    def __call__(self, T, seed):
        self.seeds.append(None if seed is None else dict(seed))
        p = T[:3, 3] - CENTER
        az = np.degrees(np.arctan2(p[1], p[0]))
        if self.blocked and self.blocked[0] <= az <= self.blocked[1]:
            return None
        return {"j1": float(np.radians(az)), "j2": float(p[2])}


def rings(n=(8, 8, 6)):
    spec = HemisphereSpec(center=tuple(CENTER), radius=0.22, elevations_deg=(35, 42, 50),
                          views_per_ring=n, azimuth_range_deg=(0, 360))
    return hemisphere_rings(spec)


def test_rings_are_swept_in_one_direction_and_alternate():
    route = plan_route(rings(), FakeIk(), {"j1": -3.0, "j2": 0.0}, [0], "j1")
    assert not route.unreachable and len(route.steps) == 22
    by_ring = [[s.joints["j1"] for s in route.steps if s.ring == r] for r in range(3)]
    assert by_ring[0] == sorted(by_ring[0])                 # starts near j1 = -3: ascending
    assert by_ring[1] == sorted(by_ring[1], reverse=True)   # next ring comes back
    assert by_ring[2] == sorted(by_ring[2])
    assert [s.ring for s in route.steps] == sorted(s.ring for s in route.steps)  # ring by ring


def test_sweep_starts_at_the_end_nearest_the_arm():
    route = plan_route(rings(), FakeIk(), {"j1": 3.0, "j2": 0.0}, [0], "j1")
    first_ring = [s.joints["j1"] for s in route.steps if s.ring == 0]
    assert first_ring == sorted(first_ring, reverse=True)
    assert abs(first_ring[0] - 3.0) < abs(first_ring[-1] - 3.0)


def test_each_view_is_reseeded_from_the_previous_one():
    ik = FakeIk()
    start = {"j1": -3.0, "j2": 0.0}
    route = plan_route(rings(), ik, start, [0], "j1")
    # last calls of the planner: one re-seeded solve per step, seeded from the previous step
    reseeds = ik.seeds[-len(route.steps):]
    expected = [start] + [s.joints for s in route.steps[:-1]]
    assert reseeds[-1] == expected[-1]
    # neighbouring views are at most 60° apart (6-view ring) and each ring starts
    # where the previous one ended, so no move swings further than that
    assert max(route.joint_steps()[1:]) <= np.radians(60) + 1e-9


def test_unreachable_views_are_reported_and_skipped():
    route = plan_route(rings(), FakeIk(blocked_deg=(100, 170)), {"j1": 0.0, "j2": 0.0}, [0], "j1")
    assert route.unreachable  # the blocked arc
    assert all(s.view_index not in route.unreachable for s in route.steps)
    assert len(route.steps) + len(route.unreachable) == 22


def test_rolls_are_tried_in_order():
    calls = []

    def solve(T, seed):
        calls.append(T)
        return {"j1": 0.0} if len(calls) % 2 == 0 else None  # first roll always fails

    route = plan_route([[np.eye(4)]], solve, {"j1": 0.0}, [180, 90], "j1")
    assert len(route.steps) == 1
    assert not np.allclose(route.steps[0].T_world_cam, np.eye(4))  # the 90° roll was used


def test_unknown_sweep_joint_rejected():
    with pytest.raises(KeyError):
        plan_route(rings(), FakeIk(), {"j1": 0.0}, [0], "j9")


def test_route_mover_moves_to_planned_joints():
    route = plan_route(rings((2, 2, 2)), FakeIk(), {"j1": 0.0, "j2": 0.0}, [0], "j1")
    moved = []

    class JointMover:
        def move_joints(self, joints):
            moved.append(joints)
            return True

    mover = RouteMover(route, JointMover())
    assert mover.move_camera_to(route.steps[2].T_world_cam)
    assert moved == [route.steps[2].joints]
    assert not mover.move_camera_to(np.eye(4))  # not part of the route


def test_joint_distance_and_seeds():
    assert joint_distance({"a": 0.0, "b": 1.0}, {"a": 0.5, "b": -1.0}) == 2.0
    seeds = ik_seeds(["a"], 3, 1.0, np.random.default_rng(0), first={"a": 0.3})
    assert seeds[0] == {"a": 0.3} and len(seeds) == 3
