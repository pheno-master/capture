import numpy as np
import pytest

from capture.core.ik import ik_seeds
from capture.core.route import (RouteMover, RouteStep, SweepPath, joint_distance, plan_base_sweep,
                                      plan_route, plan_sweep_paths)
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


TEMPLATES = [{"j2": 1.0, "j3": -0.5}, {"j2": 1.2, "j3": -0.4}, {"j2": 1.4, "j3": -0.3}]


def test_base_sweep_turns_only_the_base_joint_within_a_ring():
    route = plan_base_sweep(TEMPLATES, "j1", -2.6, 2.6, [5, 5, 3], {"j1": -2.0, "j2": 0.0, "j3": 0.0})
    assert len(route.steps) == 13 and not route.unreachable
    for ring, template in enumerate(TEMPLATES):
        steps = [s for s in route.steps if s.ring == ring]
        assert all(s.joints["j2"] == template["j2"] and s.joints["j3"] == template["j3"] for s in steps)
    first = [s.joints["j1"] for s in route.steps if s.ring == 0]
    assert first == pytest.approx(np.linspace(-2.6, 2.6, 5))  # starts at the limit nearest j1 = -2.0


def test_base_sweep_alternates_direction_and_never_swings_back():
    route = plan_base_sweep(TEMPLATES, "j1", -2.6, 2.6, [5, 5, 3], {"j1": 2.5, "j2": 0.0, "j3": 0.0})
    rings = [[s.joints["j1"] for s in route.steps if s.ring == r] for r in range(3)]
    assert rings[0][0] == pytest.approx(2.6) and rings[0][-1] == pytest.approx(-2.6)
    assert rings[1][0] == pytest.approx(-2.6) and rings[1][-1] == pytest.approx(2.6)
    assert rings[2][0] == pytest.approx(2.6)
    # the base joint never moves at a ring change
    for a, b in zip(route.steps, route.steps[1:]):
        if a.ring != b.ring:
            assert a.joints["j1"] == b.joints["j1"]


def test_base_sweep_ignores_sweep_joint_in_template_and_validates():
    route = plan_base_sweep([{"j1": 9.9, "j2": 1.0}], "j1", -1.0, 1.0, [3], {"j1": 0.0, "j2": 0.0})
    assert [s.joints["j1"] for s in route.steps] == pytest.approx([-1.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        plan_base_sweep(TEMPLATES, "j1", -1, 1, [3, 3], {"j1": 0.0})
    with pytest.raises(ValueError):
        plan_base_sweep(TEMPLATES[:1], "j1", 1, -1, [3], {"j1": 0.0})


def test_route_mover_accepts_route_steps():
    moved = []

    class JointMover:
        def move_joints(self, joints):
            moved.append(joints)
            return True

    route = plan_base_sweep(TEMPLATES[:1], "j1", -1.0, 1.0, [2], {"j1": 0.0, "j2": 0.0, "j3": 0.0})
    assert RouteMover(route, JointMover()).move_camera_to(route.steps[1])
    assert moved == [route.steps[1].joints]


def test_aim_report_for_a_camera_looking_at_the_centre():
    from capture.core.aim import aim_report
    from capture.core.geometry import look_at
    from capture.core.views import point_on_sphere

    eye = point_on_sphere(CENTER, 0.22, 30.0, 42.0)
    r = aim_report(look_at(eye, CENTER), CENTER)
    assert r.azimuth_deg == pytest.approx(30.0)
    assert r.elevation_deg == pytest.approx(42.0)
    assert r.radius_m == pytest.approx(0.22)
    assert r.off_target_deg == pytest.approx(0.0, abs=1e-6)
    assert r.axis_miss_m == pytest.approx(0.0, abs=1e-9)
    assert r.axis_height_m == pytest.approx(CENTER[2])


def test_aim_report_detects_a_sideways_miss():
    from capture.core.aim import aim_report
    from capture.core.geometry import look_at

    eye = np.array([0.2, 0.0, -0.3])
    target = CENTER + np.array([0.0, 0.05, 0.0])  # aimed 5 cm beside the axis
    r = aim_report(look_at(eye, target), CENTER)
    assert r.axis_miss_m > 0.03
    assert r.off_target_deg > 5


A = {"j2": 1.0, "j3": -0.5}   # reaching to one side
B = {"j2": -1.0, "j3": 0.5}   # mirrored: reaching to the other side
PARK = {"j1": 0.0, "j2": 0.3, "j3": 0.3}


def half_ring_paths():
    r = np.radians(95)
    return [SweepPath(0, A, -r, r, 7), SweepPath(0, B, -r, r, 7),
            SweepPath(1, {"j2": 1.2, "j3": -0.4}, -r, r, 7), SweepPath(1, {"j2": -1.2, "j3": 0.4}, -r, r, 7)]


def test_half_ring_paths_go_via_park_between_paths():
    route = plan_sweep_paths(half_ring_paths(), "j1", {"j1": 0.0, "j2": 0.3, "j3": 0.3}, transit=PARK)
    assert route.capture_count() == 28
    transits = [i for i, s in enumerate(route.steps) if not s.capture]
    assert transits == [7, 15, 23]  # one before every path but the first
    for i in transits:
        assert route.steps[i].joints == {**route.steps[i - 1].joints, **PARK}
        assert route.steps[i].view_index == -1
    # within a path only the base joint changes; templates are applied
    for p in range(4):
        steps = [s for s in route.steps if s.path == p and s.capture]
        assert len({(s.joints["j2"], s.joints["j3"]) for s in steps}) == 1
        assert max(abs(s.joints["j1"]) for s in steps) <= np.radians(95) + 1e-9


def test_each_path_starts_at_the_end_nearest_the_base_joint():
    route = plan_sweep_paths(half_ring_paths()[:2], "j1", {"j1": np.radians(90), "j2": 0.0, "j3": 0.0})
    first = [s.joints["j1"] for s in route.steps if s.path == 0]
    second = [s.joints["j1"] for s in route.steps if s.path == 1]
    assert first[0] == pytest.approx(np.radians(95))   # start near +90
    assert second[0] == pytest.approx(first[-1])       # no transit: continue from where path 0 ended


def test_session_moves_through_transits_without_capturing():
    from fakes import FakeClock, MemorySink
    from capture.core.model import CapturedFrame
    from capture.core.session import ScanSession

    route = plan_sweep_paths(half_ring_paths()[:2], "j1", {"j1": 0.0, "j2": 0.0, "j3": 0.0}, transit=PARK)
    clock, sink, moved = FakeClock(), MemorySink(), []

    class JointMover:
        def move_joints(self, joints):
            moved.append(joints)
            return True

    class Capturer:
        def capture(self):
            return CapturedFrame(np.zeros((2, 2, 3), np.uint8), 0.0, np.eye(4))

    summary = ScanSession(RouteMover(route, JointMover()), Capturer(), sink, clock,
                          lambda *a: None).run(list(route.steps))
    assert len(moved) == 15 and len(sink.frames) == 14
    assert summary.planned == 14 and summary.captured == 14


def test_failed_transit_stops_the_scan():
    from fakes import FakeClock, MemorySink
    from capture.core.session import ScanSession

    route = plan_sweep_paths(half_ring_paths()[:2], "j1", {"j1": 0.0, "j2": 0.0, "j3": 0.0}, transit=PARK)

    class JointMover:
        def move_joints(self, joints):
            return joints != {**route.steps[6].joints, **PARK}  # the transit fails

    class Capturer:
        def capture(self):
            from capture.core.model import CapturedFrame
            return CapturedFrame(np.zeros((2, 2, 3), np.uint8), 0.0, np.eye(4))

    with pytest.raises(RuntimeError, match="transit"):
        ScanSession(RouteMover(route, JointMover()), Capturer(), MemorySink(), FakeClock(),
                    lambda *a: None).run(list(route.steps))


def _wrist_fk(camera_position):
    """Fake FK: camera at a fixed point; its orientation comes from a z-y-z
    wrist (joints w4, w5, w6) and it looks along the flange's x axis, i.e.
    sideways from the wrist, like the JetCobot camera."""
    from capture.core.geometry import make_transform

    def rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def ry(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])

    cam_in_flange = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])  # camera +z = flange +x

    def fk(j):
        R = rz(j["w4"]) @ ry(j["w5"]) @ rz(j["w6"]) @ cam_in_flange
        return make_transform(R, np.asarray(camera_position, float))
    return fk


def test_auto_aim_points_the_camera_at_the_centre_within_limits():
    from capture.core.aim import aim_report, auto_aim

    fk = _wrist_fk([0.2, 0.05, -0.33])
    start = {"j1": 0.0, "w4": 0.2, "w5": 0.3, "w6": 0.8}
    assert aim_report(fk(start), CENTER).off_target_deg > 30  # starts badly aimed
    result = auto_aim(fk, start, ["w4", "w5", "w6"], CENTER, bounds=2.67)
    assert result is not None
    assert result.report.off_target_deg < 1.0
    assert result.report.axis_miss_m < 0.005
    assert all(abs(result.joints[j]) <= 2.67 for j in ("w4", "w5", "w6"))
    assert result.joints["j1"] == 0.0  # joints outside `vary` untouched


def test_auto_aim_respects_tight_limits():
    from capture.core.aim import auto_aim

    fk = _wrist_fk([0.2, 0.05, -0.33])
    result = auto_aim(fk, {"w4": 0.0, "w5": 0.0, "w6": 0.0}, ["w4", "w5", "w6"], CENTER, bounds=0.5)
    assert result is None or all(abs(result.joints[j]) <= 0.5 for j in ("w4", "w5", "w6"))


def test_auto_aim_with_a_target_position():
    from capture.core.aim import AimTarget, aim_report, auto_aim
    from capture.core.geometry import make_transform
    from capture.core.views import point_on_sphere

    wrist = _wrist_fk([0, 0, 0])

    def fk(j):  # 'a' and 'e' place the camera on a 0.23 m sphere; the wrist orients it
        T = wrist(j).copy()
        T[:3, 3] = point_on_sphere(CENTER, 0.23, np.degrees(j["a"]), np.degrees(j["e"]))
        return T

    start = {"a": 0.3, "e": 0.9, "w4": 0.2, "w5": 0.3, "w6": 0.8}
    target = AimTarget(azimuth_deg=-22.0, elevation_deg=37.0, distance_m=0.23)
    result = auto_aim(fk, start, ["a", "e", "w4", "w5", "w6"], CENTER, bounds=2.65, target=target)
    r = result.report
    assert r.off_target_deg < 1.0
    assert abs(r.azimuth_deg - -22.0) < 1.0 and abs(r.elevation_deg - 37.0) < 1.0


def test_global_aim_finds_a_far_away_solution():
    from capture.core.aim import AimTarget, global_aim
    from capture.core.views import point_on_sphere

    wrist = _wrist_fk([0, 0, 0])

    def fk(j):
        T = wrist(j).copy()
        T[:3, 3] = point_on_sphere(CENTER, 0.23, np.degrees(j["a"]), np.degrees(j["e"]))
        return T

    # start pointing far away from the target, on the wrong side
    start = {"a": 2.4, "e": 0.2, "w4": -2.0, "w5": 2.0, "w6": -1.5}
    target = AimTarget(azimuth_deg=-22.0, elevation_deg=37.0, distance_m=0.23)
    results = global_aim(fk, start, ["a", "e", "w4", "w5", "w6"], CENTER, bounds=2.65,
                         target=target, samples=1500, refine=6, rng=np.random.default_rng(1))
    best = results[0].report
    assert best.off_target_deg < 1.0
    assert abs(best.azimuth_deg - -22.0) < 1.0 and abs(best.elevation_deg - 37.0) < 1.0
    for r in results:  # every solution stays within the joint limits
        assert all(abs(r.joints[j]) <= 2.65 for j in ("a", "e", "w4", "w5", "w6"))
    # solutions are distinct
    for i, r in enumerate(results):
        for s in results[i + 1:]:
            assert max(abs(r.joints[j] - s.joints[j]) for j in ("a", "e", "w4", "w5", "w6")) > 0.5


URDF = """<robot name="r">
  <joint name="dummy_joint" type="fixed"/>
  <joint name="1_Joint" type="revolute"><limit lower="-3.05" upper="3.05" effort="0" velocity="0"/></joint>
  <joint name="2_Joint" type="revolute"><limit lower="-1.57" upper="1.57" effort="0" velocity="0"/></joint>
  <joint name="wheel" type="continuous"/>
</robot>"""


def test_urdf_joint_limits_and_search_bounds():
    from capture.core.limits import search_bounds, urdf_joint_limits

    model = urdf_joint_limits(URDF)
    assert model == {"1_Joint": (-3.05, 3.05), "2_Joint": (-1.57, 1.57)}
    b = search_bounds(["1_Joint", "2_Joint", "3_Joint"], model, {"1_Joint": [-2.67, 2.67]}, fallback=1.0)
    assert b["1_Joint"] == (-2.67, 2.67)                   # override from the config
    assert b["2_Joint"] == pytest.approx((-1.55, 1.55))    # model limit with the safety margin
    assert b["3_Joint"] == (-1.0, 1.0)                     # not in the model: fallback
    with pytest.raises(ValueError):
        search_bounds(["1_Joint"], model, {"1_Joint": [1.0, -1.0]}, fallback=1.0)


def test_auto_aim_respects_per_joint_bounds():
    from capture.core.aim import global_aim

    fk = _wrist_fk([0.2, 0.05, -0.33])
    bounds = {"w4": (-1.55, 1.55), "w5": (-3.03, 3.03), "w6": (-1.55, 1.55)}
    results = global_aim(fk, {"w4": 0.0, "w5": 0.0, "w6": 0.0}, ["w4", "w5", "w6"], CENTER, bounds=bounds,
                         samples=800, refine=4, rng=np.random.default_rng(2))
    assert results and results[0].report.off_target_deg < 1.0
    for r in results:
        for j, (lo, hi) in bounds.items():
            assert lo <= r.joints[j] <= hi
 