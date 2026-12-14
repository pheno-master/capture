import numpy as np
import pytest

from capture.core.aim import aim_report
from capture.core.config import PathAimSettings, SweepPathSettings
from capture.core.geometry import make_transform
from capture.core.route import SweepPath, plan_sweep_paths
from capture.core.sweep_paths import needs_kinematics, resolve_sweep_path, sweep_range_for_azimuths

CENTER = np.array([0.0, 0.0, -0.5])


def _ring_fk(sign=-1.0, az0_deg=158.4):
    """Fake arm: base joint b turns the camera about the plant axis (sign -1:
    clockwise, as for an arm hanging from the ceiling); e and r set its
    elevation (rad) and distance; w tilts the line of sight away from the plant."""
    def fk(j):
        az = np.radians(az0_deg) + sign * j["b"]
        e, r = j["e"], j["r"]
        p = CENTER + r * np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
        d = CENTER - p + np.array([0.0, 0.0, j["w"]])
        z = d / np.linalg.norm(d)
        x = np.cross([0.0, 0.0, 1.0], z)
        x /= np.linalg.norm(x)
        return make_transform(np.column_stack([x, np.cross(z, x), z]), p)
    return fk


BOUNDS = {"b": (-2.65, 2.65), "e": (0.0, 1.5), "r": (0.1, 0.4), "w": (-1.0, 1.0)}
A0 = {"e": np.radians(36.9), "r": 0.228, "w": 0.0}


def test_sweep_range_covers_the_requested_directions_whichever_way_the_base_turns():
    for sign in (-1.0, 1.0):
        fk = _ring_fk(sign)
        lo, hi = sweep_range_for_azimuths(fk, A0, "b", CENTER, 85, 275)
        reached = sorted(aim_report(fk({**A0, "b": b}), CENTER).azimuth_deg % 360 for b in (lo, hi))
        assert reached == pytest.approx([85, 275], abs=1e-6)
        assert np.degrees(hi - lo) == pytest.approx(190)


def test_sweep_range_detects_a_plant_off_the_base_axis():
    fk = _ring_fk()
    with pytest.raises(RuntimeError, match="axis"):
        sweep_range_for_azimuths(fk, A0, "b", CENTER + [0.3, 0, 0], 85, 275)


def test_resolve_aims_the_template_and_sets_the_range():
    p = SweepPathSettings(ring=1, joints={**A0, "w": 0.1}, views=8, aim=PathAimSettings(42, 0.22),
                          azimuth_deg=(85, 275), before=({"e": 1.2},))
    resolved = resolve_sweep_path(p, _ring_fk(), CENTER, "b", BOUNDS)
    assert resolved.aimed
    assert resolved.report.elevation_deg == pytest.approx(42, abs=1.0)
    assert resolved.report.radius_m == pytest.approx(0.22, abs=0.005)
    assert resolved.report.off_target_deg < 2
    assert resolved.report.azimuth_deg == pytest.approx(158.4, abs=1.0)  # stays on the template's side
    assert np.degrees([resolved.path.min_rad, resolved.path.max_rad]) == pytest.approx([-116.6, 73.4], abs=1.0)
    assert "b" not in resolved.path.template and resolved.path.before == ({"e": 1.2},)


def test_resolve_without_aim_keeps_the_template_and_raw_range():
    p = SweepPathSettings(ring=0, joints=A0, min_deg=-90, max_deg=90)
    resolved = resolve_sweep_path(p, _ring_fk(), CENTER, "b", BOUNDS)
    assert not resolved.aimed and dict(resolved.path.template) == A0
    assert (resolved.path.min_rad, resolved.path.max_rad) == pytest.approx((-np.pi / 2, np.pi / 2))
    assert not needs_kinematics([p]) and needs_kinematics([SweepPathSettings(0, A0, azimuth_deg=(0, 90))])


def test_resolve_rejects_unreachable_aims_and_ranges():
    tight = {**BOUNDS, "e": (0.0, np.radians(40))}
    with pytest.raises(ValueError, match="elevation"):
        resolve_sweep_path(SweepPathSettings(2, A0, aim=PathAimSettings(50, 0.22)), _ring_fk(), CENTER, "b", tight,
                           global_samples=300)
    narrow = {**BOUNDS, "b": (-1.5, 1.5)}
    with pytest.raises(ValueError, match="limits"):
        resolve_sweep_path(SweepPathSettings(0, A0, azimuth_deg=(85, 275)), _ring_fk(), CENTER, "b", narrow)


def test_waypoints_are_visited_without_images_and_change_only_their_joints():
    a = SweepPath(0, {"j2": 1.0, "j3": 0.0}, -0.5, 0.5, 2)
    b = SweepPath(0, {"j2": -1.0, "j3": 0.0}, -0.5, 0.5, 2,
                  before=({"j2": 1.5, "j3": -1.0}, {"j2": 0.0}), after=({"j3": -1.5},))
    route = plan_sweep_paths([a, b], "j1", {"j1": 0.0, "j2": 1.5, "j3": 0.0})
    assert [s.capture for s in route.steps] == [True, True, False, False, True, True, False]
    assert route.steps[2].joints == {"j1": 0.5, "j2": 1.5, "j3": -1.0}  # keeps the base joint where path A ended
    assert route.steps[3].joints == {"j1": 0.5, "j2": 0.0, "j3": -1.0}
    assert route.steps[4].joints == {"j1": 0.5, "j2": -1.0, "j3": 0.0}
    assert route.steps[-1].joints == {"j1": -0.5, "j2": -1.0, "j3": -1.5}
    assert route.capture_count() == 4


def _folded_fk():
    """Fake arm whose elevation depends on joint q with a local maximum of 44
    deg near q = 0.785; 50 deg is only reachable with q bent the other way
    (q < -1.1), like an elbow that has to fold differently."""
    ring = _ring_fk()

    def fk(j):
        e = np.radians(37 + 7 * np.sin(2 * j["q"]) + 30 * max(0.0, -0.8 - j["q"]))
        return ring({"b": j["b"], "e": e, "r": j["r"], "w": j["w"]})
    return fk


def test_resolve_searches_the_whole_range_when_the_nearby_search_falls_short():
    bounds = {"b": (-2.65, 2.65), "q": (-1.55, 1.55), "r": (0.1, 0.4), "w": (-1.0, 1.0)}
    p = SweepPathSettings(2, {"q": 0.3, "r": 0.228, "w": 0.0}, aim=PathAimSettings(50, 0.22))
    messages = []
    resolved = resolve_sweep_path(p, _folded_fk(), CENTER, "b", bounds, global_samples=600, log=messages.append)
    assert messages and "whole joint range" in messages[0]
    assert resolved.report.elevation_deg == pytest.approx(50, abs=3)
    assert resolved.path.template["q"] < -1.0
    with pytest.raises(ValueError, match="44"):  # without the whole-range search it stops at the local maximum
        resolve_sweep_path(p, _folded_fk(), CENTER, "b", bounds, global_samples=0)


def test_aim_search_keeps_the_bend_of_its_start_pose():
    from capture.core.limits import narrow_bounds
    from capture.core.sweep_paths import same_bend_bounds

    bounds = {"b": (-2.65, 2.65), "q": (-1.55, 1.55), "r": (0.1, 0.4), "w": (-1.0, 1.0)}
    assert narrow_bounds(bounds, {"q": [-3.0, 0.0]})["q"] == (-1.55, 0.0)
    with pytest.raises(ValueError):
        narrow_bounds(bounds, {"q": [2.0, 3.0]})
    assert same_bend_bounds(bounds, {"q": -0.2}, ["q"])["q"] == (-1.55, 0.0)
    assert same_bend_bounds(bounds, {"q": 0.3}, ["q"])["q"] == (0.0, 1.55)
    # 50 deg needs q < -1.1 in the fake arm: starting from q > 0 and keeping that bend, the search
    # stops at the local maximum (44 deg) instead of flipping q over
    p = SweepPathSettings(2, {"q": 0.3, "r": 0.228, "w": 0.0}, aim=PathAimSettings(50, 0.22))
    with pytest.raises(ValueError, match="44"):
        resolve_sweep_path(p, _folded_fk(), CENTER, "b", bounds, global_samples=300, keep_bend=["q"])
    p = SweepPathSettings(2, {"q": 0.3, "r": 0.228, "w": 0.0}, aim=PathAimSettings(44, 0.22))
    resolved = resolve_sweep_path(p, _folded_fk(), CENTER, "b", bounds, global_samples=300, keep_bend=["q"])
    assert 0.0 <= resolved.path.template["q"] <= 1.55


def test_route_joint_ranges_include_start_and_waypoints():
    a = SweepPath(0, {"j5": 0.1}, -0.5, 0.5, 2, after=({"j5": 3.0},))
    route = plan_sweep_paths([a], "j1", {"j1": 1.0, "j5": 0.2})
    assert route.joint_ranges() == {"j1": (-0.5, 1.0), "j5": (0.1, 3.0)}


def test_limit_violations_find_joints_a_servo_would_reject():
    from capture.core.limits import limit_violations

    bounds = {"5_Joint": (-3.02, 3.02), "6_Joint": (-1.57, 1.57)}
    steps = [{"5_Joint": 3.0192, "6_Joint": 1.27}, {"5_Joint": 3.03, "6_Joint": 1.27}, {"1_Joint": 9.0}]
    assert limit_violations(steps, bounds) == [(1, "5_Joint", 3.03)]


def test_invalid_steps_report_rejected_configurations():
    from capture.core.route import invalid_steps

    route = plan_sweep_paths([SweepPath(0, {"j2": 1.0}, -0.5, 0.5, 3)], "j1", {"j1": 0.0, "j2": 1.0})
    check = lambda j: (j["j1"] < 0.4, "collision: plant <-> 4_Link")
    assert invalid_steps(route, check) == [(2, "collision: plant <-> 4_Link")]


def test_resolve_skips_poses_that_collide_and_searches_further():
    bounds = {"b": (-2.65, 2.65), "q": (-1.55, 1.55), "r": (0.1, 0.4), "w": (-1.0, 1.0)}
    p = SweepPathSettings(1, {"q": 0.0, "r": 0.228, "w": 0.0}, aim=PathAimSettings(40, 0.22))
    plain = resolve_sweep_path(p, _folded_fk(), CENTER, "b", bounds, global_samples=0)
    assert plain.path.template["q"] > 0  # nearest pose: q bent up to ~0.1
    # pretend every pose with q > 0 puts the gripper into the plant: the search must find one with q < 0
    hits_plant = lambda j: (j["q"] <= 0, "collision: jiazhua_Link <-> plant")
    seen = []
    resolved = resolve_sweep_path(p, _folded_fk(), CENTER, "b", bounds, global_samples=600,
                                  valid=lambda j: (seen.append(j["b"]), hits_plant(j))[1])
    assert resolved.path.template["q"] <= 0 and resolved.report.elevation_deg == pytest.approx(40, abs=3)
    assert set(seen) == {0.0}  # collisions are checked with the sweep joint at 0
    with pytest.raises(ValueError, match="jiazhua_Link"):
        resolve_sweep_path(p, _folded_fk(), CENTER, "b", bounds, global_samples=300,
                           valid=lambda j: (False, "collision: jiazhua_Link <-> plant"))


def test_given_poses_must_look_at_the_plant_too():
    from capture.core.sweep_paths import MAX_AXIS_MISS_M

    assert MAX_AXIS_MISS_M == 0.025
    off = {**A0, "w": 0.15}  # line of sight tilted: misses the plant axis by more than 25 mm
    with pytest.raises(ValueError, match="as given"):
        resolve_sweep_path(SweepPathSettings(0, off), _ring_fk(), CENTER, "b", BOUNDS)
    assert resolve_sweep_path(SweepPathSettings(0, A0), _ring_fk(), CENTER, "b", BOUNDS).report.axis_miss_m < 0.001


GROUPS = (("1_Joint",), ("2_Joint", "3_Joint"), ("4_Joint",), ("6_Joint",), ("5_Joint",))


def test_split_move_takes_the_refused_move_into_side_b_one_group_at_a_time():
    from capture.core.route import split_move

    waypoint = {"1_Joint": 1.1816, "2_Joint": 0.0, "3_Joint": -1.5, "4_Joint": 0.0, "5_Joint": 2.85, "6_Joint": 0.9}
    b1 = {"1_Joint": 1.7837, "2_Joint": -0.3938, "3_Joint": -1.4514, "4_Joint": 0.9708, "5_Joint": 3.0,
          "6_Joint": 1.3557}
    steps = split_move(waypoint, b1, GROUPS)
    changed = [sorted(k for k in b1 if abs((steps[i - 1] if i else waypoint)[k] - s[k]) > 1e-9)
               for i, s in enumerate(steps + [b1])]
    # the order that worked on the robot by hand, with shoulder and elbow together
    assert changed == [["1_Joint"], ["2_Joint", "3_Joint"], ["4_Joint"], ["6_Joint"], ["5_Joint"]]
    assert split_move(waypoint, {**waypoint, "1_Joint": 0.5}, GROUPS) == []  # one group: nothing to split


def test_route_splits_transits_but_not_the_sweep_along_a_path():
    a = SweepPath(0, {"2_Joint": 1.0, "3_Joint": -0.4, "4_Joint": -0.2, "5_Joint": 0.3, "6_Joint": 0.8}, -0.5, 0.5, 3)
    b = SweepPath(1, {"2_Joint": -0.4, "3_Joint": -1.45, "4_Joint": 0.97, "5_Joint": 3.0, "6_Joint": 1.36},
                  1.0, 1.8, 3, before=({"2_Joint": 0.0, "3_Joint": -1.5, "4_Joint": 0.0, "5_Joint": 2.85},))
    start = {"1_Joint": 0.0, "2_Joint": 1.5, "3_Joint": -0.25, "4_Joint": -0.3, "5_Joint": 1.57, "6_Joint": 0.45}
    plain = plan_sweep_paths([a, b], "1_Joint", start)
    split = plan_sweep_paths([a, b], "1_Joint", start, move_groups=GROUPS)
    assert split.capture_count() == plain.capture_count() == 6
    assert [s.joints for s in split.steps if s.capture] == [s.joints for s in plain.steps if s.capture]
    assert len(split.steps) > len(plain.steps)
    prev = dict(start)
    for step in split.steps:  # every single move changes at most one group
        moved = {i for i, g in enumerate(GROUPS) if any(abs(step.joints[j] - prev[j]) > 1e-9 for j in g)}
        assert len(moved) <= 1, (step, moved)
        prev = step.joints


def test_joints_still_where_the_arm_stands_are_not_judged():
    from capture.core.limits import limit_violations

    bounds = {"2_Joint": (-1.5, 1.5)}
    start = {"1_Joint": 0.0, "2_Joint": 1.5038}  # the servo settled 0.2 deg past the park value
    steps = [{"1_Joint": 1.2, "2_Joint": 1.5038},  # split move: base first, shoulder not turned yet
             {"1_Joint": 1.2, "2_Joint": 1.0678},
             {"1_Joint": 1.2, "2_Joint": 1.52}]    # a real new target outside the limits
    assert limit_violations(steps, bounds, start=start) == [(2, "2_Joint", 1.52)]
    assert limit_violations(steps, bounds) == [(2, "2_Joint", 1.52)]  # 1.5038 counts as 1.50: allowed anyway


def test_limits_are_checked_at_two_decimals():
    from capture.core.limits import limit_violations, within

    assert within(1.5038, -1.5, 1.5) and within(-1.5049, -1.5, 1.5) and within(3.0040, -3.0, 3.0)
    assert not within(1.5051, -1.5, 1.5) and not within(3.0060, -3.0, 3.0) and not within(-0.0060, 0.0, 1.5)
    steps = [{"5_Joint": 3.0049, "6_Joint": 1.5049}, {"5_Joint": 3.0100, "6_Joint": 1.51}]
    bounds = {"5_Joint": (-3.0, 3.0), "6_Joint": (0.0, 1.5)}
    assert limit_violations(steps, bounds) == [(1, "5_Joint", 3.01), (1, "6_Joint", 1.51)]


def test_the_tightest_limit_wins_and_is_named():
    from capture.core.limits import combine_limits

    model = {"2_Joint": (-1.57, 1.57), "6_Joint": (-1.57, 1.57), "5_Joint": (-3.05, 3.05)}
    hard = {"2_Joint": (-2.27, 2.27), "6_Joint": (-3.05, 3.05), "5_Joint": (-2.85, 2.85)}
    cable = {"6_Joint": (0.0, 1.5)}
    bounds, source = combine_limits(["2_Joint", "5_Joint", "6_Joint", "7_Joint"], model, hard, cable, 1.0, margin=0.0)
    assert bounds["2_Joint"] == (-1.57, 1.57) and source["2_Joint"] == "model"  # wider hard limit: model wins
    assert bounds["5_Joint"] == (-2.85, 2.85) and source["5_Joint"] == "hard limit"
    assert bounds["6_Joint"] == (0.0, 1.5) and source["6_Joint"] == "cable"  # the cable, never the spec
    assert bounds["7_Joint"] == (-1.0, 1.0) and source["7_Joint"] == "fallback"
    _, mixed = combine_limits(["6_Joint"], model, hard, {"6_Joint": (0.0, 2.0)}, 1.0, margin=0.0)
    assert mixed["6_Joint"] == "cable / model"  # lower end from the cable, upper end from the model


def test_gap_fill_paths_get_the_looser_aiming_limits_and_only_they_do():
    from capture.core.aim import AimReport
    from capture.core.sweep_paths import MAX_AXIS_MISS_GAP_M, MAX_AXIS_MISS_M, aim_shortfall

    side_b = AimReport(3.9, 50.0, 0.22, 13.8, 0.047, -0.47)  # side B at 50 deg, 0.22 m: 47 mm, 13.8 deg
    assert MAX_AXIS_MISS_M < 0.047 <= MAX_AXIS_MISS_GAP_M == 0.05
    assert aim_shortfall(side_b, 50, 0.22) is not None  # a normal path refuses it
    assert aim_shortfall(side_b, 50, 0.22, gap_fill=True) is None  # a gap-filling path takes it
    far = AimReport(3.9, 50.0, 0.25, 14.1, 0.058, -0.47)  # the same pose 0.25 m away: 58 mm
    assert aim_shortfall(far, 50, 0.25, gap_fill=True) is not None  # over 50 mm even for a gap view
