from datetime import datetime

import pytest

import pytest
import yaml

from capture.core.capture import CaptureSettings
from capture.core.config import ParkSettings, RosSettings, ScanConfig, build_dataclass, load_config, scan_dir_name, scan_metadata
from capture.core.limits import combine_limits, limit_violations
from capture.core.route import SweepPath, plan_sweep_paths


def test_scan_config_uses_the_robot_setup_from_code(any_scan_config_path):
    scan_config_path = any_scan_config_path
    raw = yaml.safe_load(scan_config_path.read_text())
    assert "ros" not in raw and "capture" not in raw  # robot setup and capture settings live in code
    cfg = load_config(scan_config_path)
    assert isinstance(cfg, ScanConfig)
    assert cfg.ros == RosSettings() and cfg.capture == CaptureSettings()
    assert cfg.motion.route == "base_sweep" and cfg.park.enabled and cfg.obstacle.enabled


def test_scan_config_half_rings_cover_the_plant_all_round(scan_config_path):
    paths = load_config(scan_config_path).motion.base_sweep.paths
    assert sorted(p.ring for p in paths) == [0, 0, 1, 1, 2, 2]
    for ring in (0, 1, 2):
        sides = sorted(tuple(p.azimuth_deg) for p in paths if p.ring == ring)
        assert sides == [(-95, 95), (85, 275)]  # two half-rings, 10 deg overlap at each seam
    assert sum(p.views for p in paths) == 44


def test_scan_config_fixed_poses_and_waypoints_are_inside_the_hard_limits(any_scan_config_path):
    scan_config_path = any_scan_config_path
    cfg = load_config(scan_config_path)
    paths = cfg.motion.base_sweep.paths
    fixed = [dict(p.joints) for p in paths if p.aim.elevation_deg is None and p.aim.distance_m is None]
    fixed += [dict(w) for p in paths for w in (*p.before, *p.after)] + [dict(cfg.park.joints)]
    # the limits the robot applies: tightest of the robot model's (Yahboom's URDF, read from the robot at
    # run time; copied here), the hard limits and the cable limits
    urdf = {"1_Joint": (-3.05, 3.05), "2_Joint": (-1.57, 1.57), "3_Joint": (-1.57, 1.57),
            "4_Joint": (-1.57, 1.57), "5_Joint": (-3.05, 3.05), "6_Joint": (-1.57, 1.57)}
    limits, _ = combine_limits(list(cfg.ros.arm_joints), urdf, cfg.ros.joint_limits_rad, cfg.ros.cable_limits_rad,
                               cfg.ros.joint_limit_rad, margin=0.0)
    assert limit_violations(fixed, limits) == []


def test_scan_config_flips_the_elbow_only_with_the_upper_arm_out_flat(any_scan_config_path):
    scan_config_path = any_scan_config_path
    """The forearm points straight down when 2_Joint + 3_Joint = 0; that must only happen with
    2_Joint near 1.5 (at the top), never with the arm hanging over the plant."""
    cfg = load_config(scan_config_path)
    paths = [SweepPath(p.ring, p.joints, -1.0, 1.0, p.views, p.before, p.after) for p in cfg.motion.base_sweep.paths]
    route = plan_sweep_paths(paths, "1_Joint", dict(cfg.park.joints), move_groups=cfg.ros.move_groups)
    prev = dict(cfg.park.joints)
    for step in route.steps:
        # the forearm never points up toward the ceiling (2_Joint + 3_Joint is its angle from straight down;
        # within each move it changes linearly, so checking every step's end is enough)
        assert abs(step.joints["2_Joint"] + step.joints["3_Joint"]) < 1.95, step
        a = prev["2_Joint"] + prev["3_Joint"]
        b = step.joints["2_Joint"] + step.joints["3_Joint"]
        if a * b <= 0 and a != b:
            t = a / (a - b)
            q2 = prev["2_Joint"] + t * (step.joints["2_Joint"] - prev["2_Joint"])
            assert q2 > 1.4, f"forearm straight down with 2_Joint = {q2:.2f}"
        prev = step.joints
    assert route.capture_count() == sum(p.views for p in cfg.motion.base_sweep.paths)


def test_wide_config_side_a_at_full_range_side_b_fills_the_gap():
    import math
    from pathlib import Path

    from capture.core.config import JETCOBOT_JOINT_LIMITS

    cfg = load_config(Path(__file__).resolve().parents[1] / "config" / "scan_wide.yaml")
    paths = cfg.motion.base_sweep.paths
    side_a = [p for p in paths if p.joints["2_Joint"] > 0]
    side_b = [p for p in paths if p.joints["2_Joint"] < 0]
    assert sorted(p.ring for p in side_a) == sorted(p.ring for p in side_b) == [0, 1]
    assert not any(p.gap_fill for p in side_a) and all(p.gap_fill for p in side_b)
    base_span = 2 * math.degrees(JETCOBOT_JOINT_LIMITS["1_Joint"][1])
    for ring in (0, 1):
        (a,) = [p for p in side_a if p.ring == ring]
        (b,) = [p for p in side_b if p.ring == ring]
        assert 325 <= a.azimuth_deg[1] - a.azimuth_deg[0] < base_span  # side A: nearly all round
        gap = (a.azimuth_deg[1], a.azimuth_deg[0] + 360)
        assert b.azimuth_deg[0] < gap[0] and b.azimuth_deg[1] > gap[1]  # side B covers the gap, with overlap
        assert b.views <= 3
    assert sum(p.views for p in paths) == 40

def test_unknown_key_is_rejected():
    data = {"output_root": "/tmp", "plant_id": "p", "views": {"center": [0, 0, 0], "radius": 0.3, "radiuss": 1}}
    with pytest.raises(KeyError, match="views: unknown key"):
        build_dataclass(ScanConfig, data)


def test_defaults_and_nested(tmp_path):
    p = tmp_path / "c.json"
    p.write_text('{"output_root": "/data", "plant_id": "p7", "views": {"center": [0, 0, 0.1], "radius": 0.3}}')
    cfg = load_config(p)
    assert cfg.ros == RosSettings()
    assert cfg.ros.base_frame == "scan_world" and cfg.ros.arm_joints[0] == "1_Joint"  # JetCobot defaults
    assert cfg.ros.joint_limits_rad["5_Joint"] == (-2.85, 2.85) and cfg.ros.joint_limits_rad["1_Joint"] == (-2.9, 2.9)
    assert cfg.ros.joint_limits_rad["2_Joint"] == (-2.25, 2.25) and cfg.ros.joint_limits_rad["6_Joint"] == (-3.0, 3.0)
    assert cfg.ros.cable_limits_rad == {"6_Joint": (0.0, 1.5)}
    assert cfg.ros.keep_bend == ("3_Joint",) and cfg.capture.settle_time_s == 1.5
    assert cfg.views.center == (0, 0, 0.1)


def test_metadata_and_dir_name(scan_config_path):
    cfg = load_config(scan_config_path)
    t = datetime(2026, 11, 20, 14, 3, 12)
    assert scan_dir_name("plant01", t) == "scan_2026-11-20T14-03-12_plant01"
    meta = scan_metadata(cfg, t)
    assert meta["created"] == "2026-11-20T14:03:12"
    assert meta["config"]["views"]["radius"] == cfg.views.radius


def test_invalid_mover_rejected():
    with pytest.raises(ValueError, match="ros.mover"):
        RosSettings(mover="teleport")


def test_park_settings_validation(tmp_path):
    with pytest.raises(ValueError, match="park.joints"):
        ParkSettings(enabled=True)
    p = tmp_path / "c.yaml"
    p.write_text("""
output_root: /tmp
plant_id: p
views: {center: [0, 0, -0.5], radius: 0.2}
ros: {arm_joints: [j1, j2]}
park: {enabled: true, joints: {j1: 0.1, j3: 0.2}}
""")
    with pytest.raises(ValueError, match="j3"):
        load_config(p)
    p.write_text(p.read_text().replace("j3: 0.2", "j2: 0.2"))
    assert load_config(p).park.joints == {"j1": 0.1, "j2": 0.2}


def test_route_and_obstacle_settings(tmp_path):
    from capture.core.config import MotionSettings, ObstacleSettings, sweep_joint
    with pytest.raises(ValueError, match="motion.route"):
        MotionSettings(route="teleport")
    with pytest.raises(ValueError):
        ObstacleSettings(radius=0)
    p = tmp_path / "c.yaml"
    p.write_text("""
output_root: /tmp
plant_id: p
views: {center: [0, 0, -0.5], radius: 0.2}
ros: {arm_joints: [j1, j2]}
obstacle: {enabled: true, center: [0, 0, -0.6], radius: 0.15, height: 0.25}
""")
    cfg = load_config(p)
    assert cfg.obstacle.center == (0, 0, -0.6) and sweep_joint(cfg) == "j1"
    p.write_text(p.read_text() + "motion: {sweep_joint: j9}\n")
    with pytest.raises(ValueError, match="sweep_joint"):
        load_config(p)


def test_base_sweep_settings(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("""
output_root: /tmp
plant_id: p
views: {center: [0, 0, -0.5], radius: 0.2}
ros: {arm_joints: [j1, j2, j3]}
motion:
  route: base_sweep
  base_sweep:
    rings:
      - {j2: 1.0, j3: -0.5}
      - {j2: 1.2, j3: -0.4}
    views_per_ring: [12, 8]
""")
    cfg = load_config(p)
    assert cfg.motion.base_sweep.counts() == (12, 8)
    assert cfg.motion.base_sweep.rings[1] == {"j2": 1.2, "j3": -0.4}
    p.write_text(p.read_text().replace("j3: -0.4", "j9: -0.4"))
    with pytest.raises(ValueError, match="j9"):
        load_config(p)
    text = p.read_text()
    p.write_text(text[:text.index("  base_sweep:")] + "  base_sweep: {}\n")
    with pytest.raises(ValueError, match="needs motion.base_sweep.rings"):
        load_config(p)


def test_base_sweep_paths(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("""
output_root: /tmp
plant_id: p
views: {center: [0, 0, -0.5], radius: 0.2}
ros: {arm_joints: [j1, j2, j3]}
motion:
  route: base_sweep
  base_sweep:
    paths:
      - {ring: 0, joints: {j2: 1.0, j3: -0.5}, min_deg: -95, max_deg: 95, views: 7}
      - {ring: 0, joints: {j2: -1.0, j3: 0.5}}
""")
    cfg = load_config(p)
    paths = cfg.motion.base_sweep.paths
    assert len(paths) == 2 and paths[1].views == 7 and paths[1].joints == {"j2": -1.0, "j3": 0.5}
    p.write_text(p.read_text().replace("j3: 0.5}", "j3: 0.5, j7: 0}"))
    with pytest.raises(ValueError, match=r"paths\[1\]"):
        load_config(p)
    p.write_text(p.read_text().replace("views: 7}", "views: 7, colour: red}"))
    with pytest.raises(KeyError, match="colour"):
        load_config(p)


def test_sweep_path_with_aim_azimuths_and_waypoints():
    import pytest

    from capture.core.config import SweepPathSettings, build_dataclass

    p = build_dataclass(SweepPathSettings, {"ring": 1, "joints": {"2_Joint": 1.0}, "views": 8,
                                            "aim": {"elevation_deg": 42, "distance_m": 0.22},
                                            "azimuth_deg": [85, 275], "before": [{"2_Joint": 1.5}],
                                            "after": [{"3_Joint": -1.5}]})
    assert p.aim.elevation_deg == 42 and p.azimuth_deg == (85, 275)
    assert p.before == ({"2_Joint": 1.5},) and p.after == ({"3_Joint": -1.5},)
    with pytest.raises(ValueError):
        SweepPathSettings(0, {}, azimuth_deg=(275, 85))
    with pytest.raises(KeyError):
        build_dataclass(SweepPathSettings, {"ring": 0, "joints": {}, "aim": {"elevation": 42}})
    with pytest.raises(KeyError):  # joint limits are set in code, not per path
        build_dataclass(SweepPathSettings, {"ring": 0, "joints": {}, "limits": {"3_Joint": [-1.5, 0.0]}})


def test_side_a_only_variant_matches_the_wide_scan_without_side_b():
    from pathlib import Path

    config = Path(__file__).resolve().parents[1] / "config"
    wide = load_config(config / "scan_wide.yaml").motion.base_sweep.paths
    only_a = load_config(config / "scan_wide_a.yaml").motion.base_sweep.paths
    side_a = [p for p in wide if not p.gap_fill]
    assert [(p.ring, dict(p.joints), tuple(p.azimuth_deg), p.views) for p in only_a] == \
           [(p.ring, dict(p.joints), tuple(p.azimuth_deg), p.views) for p in side_a]  # same views as side A
    waypoints = [w for p in only_a for w in (*p.before, *p.after)]
    assert all(w.get("2_Joint", 1.0) > 0 for w in waypoints)  # never crosses over the plant
    assert sum(p.views for p in only_a) == 34
