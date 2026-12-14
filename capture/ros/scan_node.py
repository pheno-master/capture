"""Entry point: `ros2 run capture scan --config config/scan.yaml`.

This is the composition root: the only place where concrete ROS adapters are
created and wired into the ROS-free core. Everything it calls is tested
separately; this file only connects the parts.
"""

from __future__ import annotations

import argparse
import logging
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from ..core.aim import AimTarget, aim_report, auto_aim, global_aim
from ..core.capture import FrameCapturer
from ..core.config import ScanConfig, load_config, scan_dir_name, scan_metadata, sweep_joint
from ..core.dataset_writer import DatasetWriter
from ..core.image_io import Cv2ImageWriter
from ..core.geometry import camera_target_to_ee_target, make_transform
from ..core.limits import combine_limits, limit_violations, urdf_joint_limits
from ..core.motion import RollSearchMover, roll_about_optical_axis
from ..core.parking import JointParker, parse_joint_assignments
from ..core.route import Route, RouteMover, SweepPath, invalid_steps, plan_base_sweep, plan_route, plan_sweep_paths
from ..core.sweep_paths import ResolvedPath, needs_kinematics, resolve_sweep_path
from ..core.session import ScanSession
from ..core.views import hemisphere_rings, hemisphere_views, shell_poses
from .clock import RosClock
from .image_source import RosImageSource
from .joint_source import RosJointSource
from .tf_pose_source import TfPoseSource

STARTUP_TIMEOUT_S = 10.0
FK_READY_TIMEOUT_S = 60.0  # move_group answers FK with a transform error until its transforms have arrived


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Static hemisphere scan of one plant.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--plan-only", action="store_true", help="print the planned camera positions and exit")
    p.add_argument("--check-reach", action="store_true",
                   help="test every view with inverse kinematics only (the arm does not move) and exit")
    p.add_argument("--reach-map", action="store_true",
                   help="map which camera positions around views.center the arm can reach (no motion) and exit")
    p.add_argument("--reach-table", action="store_true",
                   help="table of reachable directions per (radius, elevation) around views.center (no motion)")
    p.add_argument("--print-joints", action="store_true", help="print the current arm joint positions and exit")
    p.add_argument("--goto-joints", metavar="NAME=RAD,...",
                   help="move the arm to these joint positions and exit (to try out a park pose)")
    p.add_argument("--park", action="store_true", help="move the arm to the configured park pose and exit")
    p.add_argument("--set-sim-joints", metavar="NAME=RAD,...",
                   help="start-up only: put MoveIt's SIMULATED arm at these joints, without planning. Refused "
                        "while any program holds the arm's serial port (--arm-port)")
    p.add_argument("--arm-port", default="/dev/ttyUSB0", help="the arm's serial port, for --set-sim-joints")
    p.add_argument("--aim", action="store_true",
                   help="show how the camera is aimed at views.center right now (for setting up base_sweep rings)")
    p.add_argument("--auto-aim", action="store_true",
                   help="find wrist joints (the last three arm joints) that point the camera at views.center; "
                        "starts from --from-joints or the current pose; moves only with --apply")
    p.add_argument("--from-joints", metavar="NAME=RAD,...", help="start pose for --auto-aim")
    p.add_argument("--target", metavar="azimuth=DEG,elevation=DEG,distance=M",
                   help="with --auto-aim: where the camera should be relative to views.center (any subset)")
    p.add_argument("--vary", metavar="JOINT,...",
                   help="with --auto-aim: joints to adjust (default: the last three, or all but the base "
                        "joint with --target)")
    p.add_argument("--apply", action="store_true", help="with --auto-aim: move the arm to the (best) result")
    p.add_argument("--global", dest="global_search", action="store_true",
                   help="with --auto-aim: search the whole joint range instead of refining near the start pose")
    p.add_argument("--samples", type=int, default=3000, help="with --auto-aim --global: random samples to try")
    p.add_argument("--try-limits", metavar="JOINT=LO:HI,...",
                   help="with --auto-aim: search with these limits instead of the hard limits from code, to see "
                        "whether wider limits would help (e.g. 6_Joint=-1.5:1.5). Only for the search: scans "
                        "keep the hard limits, and --apply is refused")
    p.add_argument("--plan-route", action="store_true",
                   help="plan the scan route with the plant obstacle and print it (the arm does not move)")
    return p.parse_args(argv)


def print_plan(cfg: ScanConfig) -> None:
    views = hemisphere_views(cfg.views)
    print(f"{len(views)} planned views (camera positions in {cfg.ros.base_frame}, metres):")
    for i, T in enumerate(views):
        x, y, z = T[:3, 3]
        print(f"  {i:3d}: ({x:+.3f}, {y:+.3f}, {z:+.3f})")


def wait_for(fn, what: str, timeout_s: float, clock: RosClock):
    """Poll fn() until it returns something other than None."""
    deadline = clock.now() + timeout_s
    while clock.now() < deadline:
        value = fn()
        if value is not None:
            return value
        clock.sleep(0.2)
    raise RuntimeError(f"timed out waiting for {what}")


def build_ik(node: Node, cfg: ScanConfig, attempts: int | None = None):
    """IK client for the move_group mover, or None if no arm joints are configured."""
    r = cfg.ros
    if not r.arm_joints:
        return None
    from .ik_client import IkClient

    fallback = dict(r.ik_fallback_seed) or {j: 0.0 for j in r.arm_joints}
    ik = IkClient(node, r.planning_group, r.ee_link, r.base_frame, tuple(r.arm_joints),
                  attempts=attempts or r.ik_attempts, timeout_s=r.ik_timeout_s, fallback_seed=fallback)
    if not ik.wait_for_service(STARTUP_TIMEOUT_S):
        raise RuntimeError("no /compute_ik service: is move_group running?")
    return ik


def build_mover(node: Node, cfg: ScanConfig, T_ee_cam: np.ndarray):
    """The robot-specific motion backend, chosen by ros.mover in the config."""
    r = cfg.ros
    if r.mover == "move_group":
        from .move_group_mover import MoveGroupMover

        mover = MoveGroupMover(node, r.planning_group, r.ee_link, r.base_frame, T_ee_cam, ik=build_ik(node, cfg))
        if not mover.wait_for_server(STARTUP_TIMEOUT_S):
            raise RuntimeError("no MoveGroup action server: is move_group (e.g. demo.launch.py) running?")
        return mover
    from moveit.planning import MoveItPy  # only needed for the moveit_py backend

    from .moveit_mover import MoveItMover

    moveit = MoveItPy(node_name=f"{node.get_name()}_moveit")
    return MoveItMover(moveit, r.planning_group, r.ee_link, r.base_frame, T_ee_cam, node.get_logger())


def _reach_tester(node: Node, cfg: ScanConfig, attempts: int | None = None):
    """Returns (reachable(T_world_cam) -> bool, current camera pose)."""
    if not cfg.ros.arm_joints:
        raise RuntimeError("reach checks need ros.arm_joints in the config")
    clock = RosClock(node)
    poses = TfPoseSource(node, cfg.ros.base_frame, cfg.ros.camera_frame, cfg.ros.tf_timeout_s)
    T_ee_cam = wait_for(lambda: poses.static_transform(cfg.ros.ee_link, cfg.ros.camera_frame),
                        f"tf {cfg.ros.ee_link} <- {cfg.ros.camera_frame}", STARTUP_TIMEOUT_S, clock)
    T_now = wait_for(lambda: poses.static_transform(cfg.ros.base_frame, cfg.ros.camera_frame),
                     f"tf {cfg.ros.base_frame} <- {cfg.ros.camera_frame}", STARTUP_TIMEOUT_S, clock)
    ik = build_ik(node, cfg, attempts)

    def reachable(T_world_cam: np.ndarray) -> bool:
        return ik.solve(camera_target_to_ee_target(T_world_cam, T_ee_cam)) is not None

    sanity = reachable(T_now)
    print(f"sanity check, current camera pose: {'OK' if sanity else 'FAILED'}")
    if not sanity:
        print("  -> IK cannot even reach the pose the arm is in now: check arm_joints, ee_link, base_frame")
        errors = sorted(set(ik.last_errors))
        print(f"  -> MoveIt's answer per attempt: {', '.join(errors) if errors else 'none'}")
        x, y, z = T_now[:3, 3]
        print(f"  -> current camera position in {cfg.ros.base_frame}: ({x:+.3f}, {y:+.3f}, {z:+.3f}) m")
    return reachable, T_now


def _reachable_any_roll(reachable, T: np.ndarray, rolls) -> list[bool]:
    return [reachable(roll_about_optical_axis(T, r)) for r in rolls]


def _reachable_with_some_roll(reachable, T: np.ndarray, rolls) -> bool:
    """Like any(_reachable_any_roll(...)) but stops at the first roll that works."""
    return any(reachable(roll_about_optical_axis(T, r)) for r in rolls)


def build_joint_mover(node: Node, cfg: ScanConfig):
    """A mover for joint goals only (no camera or hand-eye needed)."""
    if cfg.ros.mover != "move_group":
        raise RuntimeError("joint goals and parking need ros.mover: move_group")
    from .move_group_mover import MoveGroupMover

    mover = MoveGroupMover(node, cfg.ros.planning_group, cfg.ros.ee_link, cfg.ros.base_frame, np.eye(4))
    if not mover.wait_for_server(STARTUP_TIMEOUT_S):
        raise RuntimeError("no MoveGroup action server: is move_group (e.g. demo.launch.py) running?")
    return mover


def print_joints(node: Node, cfg: ScanConfig) -> None:
    clock = RosClock(node)
    joints = RosJointSource(node, cfg.ros.joint_states_topic)
    positions = wait_for(lambda: joints.joint_positions() or None, cfg.ros.joint_states_topic, STARTUP_TIMEOUT_S, clock)
    names = cfg.ros.arm_joints or tuple(positions)
    print("current joint positions (rad):")
    for n in names:
        print(f"  {n}: {positions.get(n, float('nan')):+.4f}")
    print("\nas a park pose:\npark:\n  enabled: true\n  joints:")
    for n in names:
        print(f"    {n}: {positions.get(n, float('nan')):.4f}")


def goto_joints(node: Node, cfg: ScanConfig, joints: dict[str, float]) -> None:
    """Move to a joint configuration; raises (non-zero exit code) if that fails,
    so scripts such as start_robot.sh can stop instead of carrying on."""
    if not build_joint_mover(node, cfg).move_joints(joints):
        raise RuntimeError("move FAILED: see the move_group window for the reason")
    print("reached")


def check_reach(node: Node, cfg: ScanConfig) -> None:
    """Report which planned views (and which rolls) have an IK solution."""
    reachable, _ = _reach_tester(node, cfg)
    rolls = cfg.motion.roll_candidates_deg
    views = hemisphere_views(cfg.views)
    print(f"\n{'view':>4}  {'position (m)':^26}  " + "  ".join(f"{r:>5.0f}°" for r in rolls))
    total = 0
    for i, T in enumerate(views):
        hits = _reachable_any_roll(reachable, T, rolls)
        total += any(hits)
        x, y, z = T[:3, 3]
        print(f"{i:4d}  ({x:+.3f}, {y:+.3f}, {z:+.3f})  " + "  ".join(f"{'yes' if h else '-':>6}" for h in hits))
    print(f"\n{total}/{len(views)} views reachable with at least one roll")


REACH_MAP_RADII = (0.10, 0.15, 0.20, 0.25, 0.30)
REACH_MAP_ELEVATIONS = (85, 70, 55, 40, 25, 10)
REACH_MAP_AZIMUTHS = tuple(range(0, 360, 30))
REACH_MAP_IK_ATTEMPTS = 3  # fewer than a scan: the map tests up to 360 positions x 4 rolls


def reach_map(node: Node, cfg: ScanConfig) -> None:
    """For each radius, a grid of elevation x azimuth around views.center:
    '#' = the camera can be placed there looking at the centre (any roll)."""
    reachable, _ = _reach_tester(node, cfg, REACH_MAP_IK_ATTEMPTS)
    rolls = cfg.motion.roll_candidates_deg
    c = cfg.views.center
    print(f"\nreach map around centre ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f}) m in {cfg.ros.base_frame}")
    print("azimuth 0° = +x (away from the arm), 180° = towards the arm; '#' reachable, '.' not\n")
    header = "elev \\ azim " + " ".join(f"{a:>3d}" for a in REACH_MAP_AZIMUTHS)
    for radius in REACH_MAP_RADII:
        grid = shell_poses(c, radius, REACH_MAP_ELEVATIONS, REACH_MAP_AZIMUTHS, cfg.views.up)
        print(f"radius {radius:.2f} m")
        print(header)
        count = 0
        for el, row in zip(REACH_MAP_ELEVATIONS, grid):
            marks = ["#" if _reachable_with_some_roll(reachable, T, rolls) else "." for T in row]
            count += marks.count("#")
            print(f"{el:>9d}°  " + " ".join(f"{m:>3}" for m in marks))
        print(f"  {count} reachable\n", flush=True)


REACH_TABLE_RADII = (0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32)
REACH_TABLE_ELEVATIONS = (75, 70, 65, 60, 55, 50, 45, 40, 35, 30, 25)
REACH_TABLE_AZIMUTHS = (0, 60, 120, 180, 240, 300)


def reach_table(node: Node, cfg: ScanConfig) -> None:
    """For each (elevation, radius) around views.center: how many of a few
    directions around the plant are reachable. Pick one cell per ring, with a
    radius that keeps the camera outside the leaves, and put the pairs in
    views.elevations_deg / views.radii."""
    reachable, _ = _reach_tester(node, cfg, REACH_MAP_IK_ATTEMPTS)
    rolls = cfg.motion.roll_candidates_deg
    c = cfg.views.center
    n = len(REACH_TABLE_AZIMUTHS)
    print(f"\nreachable directions (of {n}, every {360 // n}°) around ({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f}) m "
          f"in {cfg.ros.base_frame}\n")
    print("elev \\ radius " + " ".join(f"{r:>5.2f}" for r in REACH_TABLE_RADII))
    for el in REACH_TABLE_ELEVATIONS:
        cells = []
        for r in REACH_TABLE_RADII:
            row = shell_poses(c, r, [el], REACH_TABLE_AZIMUTHS, cfg.views.up)[0]
            k = sum(_reachable_with_some_roll(reachable, T, rolls) for T in row)
            cells.append(f"{k if k else '.':>5}")
        print(f"{el:>11d}°  " + " ".join(cells), flush=True)
    print(f"\n{n} = reachable all the way round; '.' = not at all")


def build_obstacle(node: Node, cfg: ScanConfig, poses: TfPoseSource, clock: RosClock):
    """The plant cylinder for move_group's planning scene, or None if disabled."""
    o = cfg.obstacle
    if not o.enabled:
        return None
    from .planning_scene import PlanningSceneObstacle

    T_planning_base = wait_for(lambda: poses.static_transform(o.planning_frame, cfg.ros.base_frame),
                               f"tf {o.planning_frame} <- {cfg.ros.base_frame}", STARTUP_TIMEOUT_S, clock)
    T_planning_cylinder = T_planning_base @ make_transform(np.eye(3), np.asarray(o.center, float))
    obstacle = PlanningSceneObstacle(node, o.planning_frame, T_planning_cylinder, o.radius, o.height)
    if not obstacle.wait_for_service(STARTUP_TIMEOUT_S):
        raise RuntimeError("no /apply_planning_scene service: is move_group running?")
    return obstacle


def current_arm_joints(cfg: ScanConfig, joints: RosJointSource, clock: RosClock) -> dict[str, float]:
    positions = wait_for(lambda: joints.joint_positions() or None, cfg.ros.joint_states_topic, STARTUP_TIMEOUT_S, clock)
    return {n: positions[n] for n in cfg.ros.arm_joints}


def build_camera_fk(node: Node, cfg: ScanConfig, poses: TfPoseSource, clock: RosClock, T_ee_cam: np.ndarray):
    """fk(joints) -> camera pose in ros.base_frame (or None), via move_group's /compute_fk."""
    from .fk_client import FkClient

    T_world_model = wait_for(lambda: poses.static_transform(cfg.ros.base_frame, cfg.ros.model_frame),
                             f"tf {cfg.ros.base_frame} <- {cfg.ros.model_frame}", STARTUP_TIMEOUT_S, clock)
    fk_client = FkClient(node, cfg.ros.ee_link, cfg.ros.model_frame)
    if not fk_client.wait_for_service(STARTUP_TIMEOUT_S):
        raise RuntimeError("no /compute_fk service: is move_group running?")
    home = {j: 0.0 for j in cfg.ros.arm_joints}
    if fk_client.pose(home) is None:  # right after start-up move_group may not have all transforms yet
        print(f"forward kinematics not ready yet ({fk_client.last_error}); waiting up to {FK_READY_TIMEOUT_S:.0f} s ...",
              flush=True)
    if not fk_client.wait_until_answering(home, FK_READY_TIMEOUT_S):
        raise RuntimeError(f"forward kinematics does not work yet: {fk_client.last_error} "
                           f"(link {cfg.ros.ee_link}, frame {cfg.ros.model_frame}). If move_group was just "
                           f"started, wait until it prints 'You can start planning now!' and try again.")

    failures = [0]

    def fk(joints):
        T_model_ee = fk_client.pose(dict(joints))
        if T_model_ee is None:
            failures[0] += 1
            if failures[0] <= 3:  # say why, without flooding the output during a search
                values = ", ".join(f"{k}={v:.3f}" for k, v in joints.items())
                node.get_logger().warning(f"forward kinematics failed ({fk_client.last_error}) for {values}")
            return None
        return T_world_model @ T_model_ee @ T_ee_cam
    return fk


def plan_scan_route(node: Node, cfg: ScanConfig, T_ee_cam: np.ndarray, start: dict[str, float]) -> Route:
    """Plan every view's joint configuration (with any obstacle already in the scene)."""
    ik = build_ik(node, cfg)
    if ik is None:
        raise RuntimeError("motion.route: sweep needs ros.arm_joints")

    def solve(T_world_cam: np.ndarray, seed):
        return ik.solve(camera_target_to_ee_target(T_world_cam, T_ee_cam), seed)

    return plan_route(hemisphere_rings(cfg.views), solve, start, cfg.motion.roll_candidates_deg, sweep_joint(cfg))


def plan_configured_route(node: Node, cfg: ScanConfig, T_ee_cam: np.ndarray, start: dict[str, float],
                          fk=None) -> Route:
    """The planned route, refused if any step has a joint outside its limits
    (the tightest of the robot model's, the hard limits and the cable limits)."""
    route = _plan_configured_route(node, cfg, T_ee_cam, start, fk)
    if cfg.ros.arm_joints:
        bounds = joint_search_bounds(node, cfg, list(cfg.ros.arm_joints), margin=0.0)
        bad = limit_violations([s.joints for s in route.steps], bounds, start=route.start)
        if bad:
            lines = "\n".join(f"  step {i}: {j} = {v:+.4f} rad, allowed {bounds[j][0]:+.4f} .. {bounds[j][1]:+.4f}"
                               for i, j, v in bad)
            raise RuntimeError("the route has joints outside their limits; the servo would ignore those moves "
                               f"(the real arm stays put while MoveIt thinks it moved):\n{lines}")
        check_route_collisions(node, cfg, route)
    return route


def state_validity_client(node: Node, cfg: ScanConfig):
    """Collision checks against move_group's planning scene (with the plant cylinder, if added)."""
    from .state_validity import StateValidityClient

    validity = StateValidityClient(node, cfg.ros.planning_group)
    if not validity.wait_for_service(STARTUP_TIMEOUT_S):
        raise RuntimeError("no /check_state_validity service: is move_group running?")
    return validity


def check_route_collisions(node: Node, cfg: ScanConfig, route: Route) -> None:
    """Refuse a route with a step where the arm collides with the plant cylinder
    or itself: move_group would reject the move (error 99999) mid-scan."""
    validity = state_validity_client(node, cfg)
    bad = invalid_steps(route, lambda joints: validity.check(dict(joints)))
    if bad:
        lines = "\n".join(f"  step {i} ({'view ' + str(route.steps[i].view_index) if route.steps[i].capture else 'waypoint'}"
                           f", ring {route.steps[i].ring}, path {route.steps[i].path}): {reason}" for i, reason in bad)
        raise RuntimeError(f"{len(bad)} planned step(s) would collide, so move_group would refuse them:\n{lines}")
    print(f"collision check: all {len(route.steps)} steps are free (plant cylinder and the arm itself)")


def _plan_configured_route(node: Node, cfg: ScanConfig, T_ee_cam: np.ndarray, start: dict[str, float],
                           fk=None) -> Route:
    """The route for motion.route: an IK-planned sweep, or base-joint-only rings.
    Base-sweep paths with `aim` or `azimuth_deg` need `fk` (camera forward kinematics)."""
    if cfg.motion.route == "base_sweep":
        b = cfg.motion.base_sweep
        if b.paths:
            if needs_kinematics(b.paths):
                if fk is None:
                    raise RuntimeError("base_sweep paths with aim or azimuth_deg need forward kinematics")
                print("working out the sweep paths (aim, base joint ranges); this can take a minute ...", flush=True)
                bounds = joint_search_bounds(node, cfg, list(cfg.ros.arm_joints))
                validity = state_validity_client(node, cfg)
                resolved = []
                for i, p in enumerate(b.paths):
                    resolved.append(resolve_sweep_path(
                        p, fk, cfg.views.center, sweep_joint(cfg), bounds, keep_bend=cfg.ros.keep_bend,
                        valid=lambda joints: validity.check(dict(joints)),
                        log=lambda m: print(m, flush=True),
                        progress=lambda done, total: print(f"  {done}/{total} samples", flush=True)))
                    print_resolved_path(i, resolved[-1], cfg)
                paths = [r.path for r in resolved]
            else:
                paths = [SweepPath(p.ring, p.joints, np.radians(p.min_deg), np.radians(p.max_deg), p.views,
                                   p.before, p.after) for p in b.paths]
            transit = None
            if b.transit_via_park:
                if not cfg.park.enabled:
                    raise RuntimeError("motion.base_sweep.transit_via_park needs park.enabled and park.joints")
                transit = dict(cfg.park.joints)
            return plan_sweep_paths(paths, sweep_joint(cfg), start, transit, move_groups=cfg.ros.move_groups)
        return plan_base_sweep(b.rings, sweep_joint(cfg), np.radians(b.min_deg), np.radians(b.max_deg),
                               b.counts(), start)
    return plan_scan_route(node, cfg, T_ee_cam, start)


def print_resolved_path(index: int, r: ResolvedPath, cfg: ScanConfig) -> None:
    """One resolved base-sweep path, with its joints ready to paste into the config."""
    rep = r.report
    how = "aimed" if r.aimed else "as given"
    print(f"path {index} (ring {r.path.ring}, {how}): elevation {rep.elevation_deg:5.1f} deg, distance "
          f"{rep.radius_m:.3f} m, {rep.off_target_deg:.1f} deg off target, axis miss {1000 * rep.axis_miss_m:.0f} mm; "
          f"{sweep_joint(cfg)} {np.degrees(r.path.min_rad):+.1f} .. {np.degrees(r.path.max_rad):+.1f} deg")
    print("    joints: {" + ", ".join(f"{k}: {v:.4f}" for k, v in r.path.template.items()) + "}")


def low_camera(T_world_cam: np.ndarray, cfg: ScanConfig, clearance_m: float = 0.03) -> bool:
    """Camera over the plant cylinder and less than `clearance_m` above its top."""
    o = cfg.obstacle
    if not o.enabled:
        return False
    x, y, z = T_world_cam[:3, 3]
    over = np.hypot(x - o.center[0], y - o.center[1]) < o.radius + clearance_m
    return over and z < o.center[2] + o.height / 2 + clearance_m


def print_route(route: Route, cfg: ScanConfig, fk=None) -> None:
    """The planned steps. With `fk`, camera positions of joint-space steps are
    shown too, and steps where the camera is low over the plant are flagged."""
    sj = sweep_joint(cfg)
    limit = cfg.motion.max_joint_step_rad
    print(f"\n{'step':>4} {'view':>4} {'ring':>4} {'path':>4}  {'camera position (m)':^26}  "
          f"{sj + ' [deg]':>14}  largest joint move")
    for i, (step, move) in enumerate(zip(route.steps, route.joint_steps())):
        T = step.T_world_cam if step.T_world_cam is not None else (fk(step.joints) if fk is not None else None)
        if T is not None:
            x, y, z = T[:3, 3]
            position = f"({x:+.3f}, {y:+.3f}, {z:+.3f})"
        else:
            position = "(joint-space step)"
        if not step.capture:
            position += " waypoint"
        view = f"{step.view_index:4d}" if step.capture else "   -"
        flag = "  <-- large move" if move > limit and step.capture else ""
        if T is not None and low_camera(T, cfg):
            flag += "  <-- camera low over the plant"
        print(f"{i:4d} {view} {step.ring:4d} {step.path:4d}  {position:^26}  "
              f"{np.degrees(step.joints[sj]):14.1f}  {np.degrees(move):6.1f} deg{flag}")
    ranges = route.joint_ranges()
    if ranges:
        print("\njoint ranges over the scan (the camera cable must allow the wrist ranges):")
        for j, (lo, hi) in ranges.items():
            print(f"  {j:>8}: {np.degrees(lo):+7.1f} .. {np.degrees(hi):+7.1f} deg  ({np.degrees(hi - lo):5.1f} deg)")
    print(f"\n{route.capture_count()} views in the route", end="")
    print(f"; unreachable (no collision-free IK): {list(route.unreachable)}" if route.unreachable else "")


def with_obstacle(obstacle, fn):
    """Run fn with the plant obstacle in the planning scene, removing it afterwards."""
    if obstacle is not None and not obstacle.add():
        raise RuntimeError("could not add the plant obstacle to the planning scene")
    try:
        return fn()
    finally:
        if obstacle is not None:
            obstacle.remove()


def show_aim(node: Node, cfg: ScanConfig) -> None:
    """--aim: the current camera pose relative to the plant centre, plus the
    joint values to paste as a base_sweep ring template."""
    clock = RosClock(node)
    poses = TfPoseSource(node, cfg.ros.base_frame, cfg.ros.camera_frame, cfg.ros.tf_timeout_s)
    T = wait_for(lambda: poses.static_transform(cfg.ros.base_frame, cfg.ros.camera_frame),
                 f"tf {cfg.ros.base_frame} <- {cfg.ros.camera_frame}", STARTUP_TIMEOUT_S, clock)
    r = aim_report(T, cfg.views.center)
    print(f"camera relative to the plant centre {tuple(cfg.views.center)}:")
    print(f"  direction (azimuth){r.azimuth_deg:6.1f} deg   (0 = +x of {cfg.ros.base_frame})")
    print(f"  elevation          {r.elevation_deg:6.1f} deg")
    print(f"  distance           {r.radius_m:6.3f} m")
    print(f"  off target         {r.off_target_deg:6.1f} deg   (0 = looking straight at the centre)")
    print(f"  line of sight misses the rotation axis by {r.axis_miss_m * 1000:.0f} mm, "
          f"closest at z = {r.axis_height_m:+.3f} m")
    if r.axis_miss_m > 0.02:
        print("  -> for a base sweep, adjust the wrist so the line of sight crosses the axis (miss < ~20 mm)")
    if cfg.ros.arm_joints:
        current = current_arm_joints(cfg, RosJointSource(node, cfg.ros.joint_states_topic), clock)
        others = {k: round(v, 4) for k, v in current.items() if k != sweep_joint(cfg)}
        print(f"\nas a base_sweep ring template:\n      - {others}")


def print_aim(r, center) -> None:
    print(f"  direction {r.azimuth_deg:6.1f} deg, elevation {r.elevation_deg:5.1f} deg, distance {r.radius_m:.3f} m, "
          f"off target {r.off_target_deg:5.1f} deg, axis miss {r.axis_miss_m * 1000:.0f} mm "
          f"(closest at z = {r.axis_height_m:+.3f} m)")


def joint_search_bounds(node: Node, cfg: ScanConfig, vary: list[str],
                        margin: float = 0.02) -> dict[str, tuple[float, float]]:
    """Per-joint limits: the tightest of the robot model's (from /robot_description),
    the hard limits and the cable limits (all set in code). Printed for checking."""
    from .robot_model import fetch_robot_description

    xml = fetch_robot_description(node)
    model = urdf_joint_limits(xml) if xml else {}
    if not model:
        print(f"no joint limits from /robot_description: using +-{cfg.ros.joint_limit_rad:.2f} rad")
    bounds, source = combine_limits(vary, model, cfg.ros.joint_limits_rad, cfg.ros.cable_limits_rad,
                                    cfg.ros.joint_limit_rad, margin)
    print("joint limits used: " + ", ".join(f"{j} [{lo:+.2f}, {hi:+.2f}] ({source[j]})"
                                             for j, (lo, hi) in bounds.items()))
    return bounds


def parse_target(text: str | None) -> AimTarget | None:
    """'azimuth=-22,elevation=37,distance=0.23' (any subset) -> AimTarget."""
    if not text:
        return None
    values = parse_joint_assignments(text)
    unknown = set(values) - {"azimuth", "elevation", "distance"}
    if unknown:
        raise ValueError(f"--target: unknown key(s) {sorted(unknown)}; use azimuth, elevation, distance")
    return AimTarget(values.get("azimuth"), values.get("elevation"), values.get("distance"))


def print_aim_result(cfg: ScanConfig, result, center) -> None:
    print_aim(result.report, center)
    others = {k: round(v, 4) for k, v in result.joints.items() if k != sweep_joint(cfg)}
    goto = ",".join(f"{k}={v:.4f}" for k, v in result.joints.items())
    print(f"  --goto-joints \"{goto}\"")
    print(f"  joints: {others}")


def parse_try_limits(text: str | None) -> dict[str, tuple[float, float]]:
    """'6_Joint=-1.5:1.5,4_Joint=-1.57:1.57' -> {joint: (lo, hi)}."""
    limits: dict[str, tuple[float, float]] = {}
    for part in filter(None, (t.strip() for t in (text or "").split(","))):
        try:
            name, rng = part.split("=")
            lo, hi = (float(v) for v in rng.split(":"))
        except ValueError:
            raise ValueError(f"--try-limits: expected JOINT=LO:HI, got {part!r}") from None
        if not lo < hi:
            raise ValueError(f"--try-limits: {name} needs LO < HI")
        limits[name.strip()] = (lo, hi)
    return limits


def run_auto_aim(node: Node, cfg: ScanConfig, from_joints: dict[str, float] | None, apply: bool,
                 target: AimTarget | None = None, vary: list[str] | None = None,
                 global_search: bool = False, samples: int = 3000,
                 try_limits: dict[str, tuple[float, float]] | None = None) -> None:
    """--auto-aim: joints that aim the camera at views.center (optionally from
    a target position), via forward kinematics only."""

    if len(cfg.ros.arm_joints) < 4:
        raise RuntimeError("--auto-aim needs ros.arm_joints (it varies the last three)")
    clock = RosClock(node)
    poses = TfPoseSource(node, cfg.ros.base_frame, cfg.ros.camera_frame, cfg.ros.tf_timeout_s)
    T_ee_cam = wait_for(lambda: poses.static_transform(cfg.ros.ee_link, cfg.ros.camera_frame),
                        f"tf {cfg.ros.ee_link} <- {cfg.ros.camera_frame}", STARTUP_TIMEOUT_S, clock)
    fk = build_camera_fk(node, cfg, poses, clock, T_ee_cam)

    start = current_arm_joints(cfg, RosJointSource(node, cfg.ros.joint_states_topic), clock)
    if from_joints:
        start.update(from_joints)
    center = cfg.views.center
    T_start = fk(start)
    if T_start is None:
        raise RuntimeError("forward kinematics failed for the start pose")
    print("start pose:")
    print_aim(aim_report(T_start, center), center)

    if vary is None:
        base = sweep_joint(cfg)
        vary = [j for j in cfg.ros.arm_joints if j != base] if target else list(cfg.ros.arm_joints[-3:])
    unknown = set(vary) - set(cfg.ros.arm_joints)
    if unknown:
        raise ValueError(f"--vary: joint(s) not in ros.arm_joints: {sorted(unknown)}")
    if target:
        wanted = [f"{k} {v:g}" for k, v in (("direction", target.azimuth_deg), ("elevation", target.elevation_deg),
                                              ("distance", target.distance_m)) if v is not None]
        print(f"target: {', '.join(wanted)}")
    bounds = joint_search_bounds(node, cfg, vary)
    if try_limits:
        if apply:
            raise ValueError("--try-limits is only for searching: --apply would move outside the hard limits")
        unknown = set(try_limits) - set(vary)
        if unknown:
            raise ValueError(f"--try-limits: joint(s) not searched: {sorted(unknown)}")
        bounds = {**bounds, **try_limits}
        print("TRYING wider limits (search only): " + ", ".join(f"{j} [{lo:+.2f}, {hi:+.2f}]"
                                                              for j, (lo, hi) in try_limits.items()))
    if global_search:
        print(f"global search over {', '.join(vary)}, {samples} samples; this can take a few minutes ...", flush=True)
        t0 = clock.now()
        results = global_aim(fk, start, vary, center, bounds, target=target, samples=samples,
                             progress=lambda done, total: print(f"  {done}/{total} samples", flush=True))
        print(f"done in {clock.now() - t0:.0f} s")
        if not results:
            print("no configuration within the joint limits could be evaluated")
            return
        for rank, r in enumerate(results[:3], start=1):
            print(f"\nsolution {rank}:")
            print_aim_result(cfg, r, center)
        result = results[0]
        if result.report.axis_miss_m > 0.02 or result.report.off_target_deg > 5:
            print("\n  -> even the best pose in the whole joint range does not aim at the plant from there:"
                  "\n     with this camera mount that view is out of reach (see the camera re-mount option)")
        if apply:
            print("\nmoving to solution 1 ...")
            goto_joints(node, cfg, result.joints)
        return

    print(f"searching {', '.join(vary)}; this can take a minute ...", flush=True)
    result = auto_aim(fk, start, vary, center, bounds, target=target)
    if result is None:
        print("no wrist configuration within the joint limits could be evaluated")
        return
    print("best pose:")
    print_aim(result.report, center)
    others = {k: round(v, 4) for k, v in result.joints.items() if k != sweep_joint(cfg)}
    goto = ",".join(f"{k}={v:.4f}" for k, v in result.joints.items())
    print(f"\n--goto-joints \"{goto}\"")
    print(f"\nas a base_sweep path template:\n         joints: {others}")
    if result.report.axis_miss_m > 0.02:
        hint = "try another start pose (--from-joints)" if target else "add --target to let joints 2-3 move too"
        print(f"\n  -> still misses the axis by more than 20 mm: {hint}")
    if apply:
        goto_joints(node, cfg, result.joints)


def plan_route_only(node: Node, cfg: ScanConfig) -> None:
    """--plan-route: the route the scan would take, without moving the arm.
    It starts from the park pose if one is configured, otherwise from the
    current pose."""
    clock = RosClock(node)
    poses = TfPoseSource(node, cfg.ros.base_frame, cfg.ros.camera_frame, cfg.ros.tf_timeout_s)
    T_ee_cam = wait_for(lambda: poses.static_transform(cfg.ros.ee_link, cfg.ros.camera_frame),
                        f"tf {cfg.ros.ee_link} <- {cfg.ros.camera_frame}", STARTUP_TIMEOUT_S, clock)
    start = current_arm_joints(cfg, RosJointSource(node, cfg.ros.joint_states_topic), clock)
    if cfg.park.enabled:
        start.update(cfg.park.joints)
    fk = build_camera_fk(node, cfg, poses, clock, T_ee_cam)
    obstacle = build_obstacle(node, cfg, poses, clock)
    route = with_obstacle(obstacle, lambda: plan_configured_route(node, cfg, T_ee_cam, start, fk))
    print_route(route, cfg, fk)


def run_scan(node: Node, cfg: ScanConfig) -> Path:
    clock = RosClock(node)
    images = RosImageSource(node, cfg.ros.image_topic, cfg.ros.camera_info_topic)
    poses = TfPoseSource(node, cfg.ros.base_frame, cfg.ros.camera_frame, cfg.ros.tf_timeout_s)
    joints = RosJointSource(node, cfg.ros.joint_states_topic)

    intrinsics = images.wait_for_intrinsics(STARTUP_TIMEOUT_S)
    if intrinsics is None:
        raise RuntimeError(f"no CameraInfo on {cfg.ros.camera_info_topic}")
    T_ee_cam: np.ndarray = wait_for(lambda: poses.static_transform(cfg.ros.ee_link, cfg.ros.camera_frame),
                                    f"hand–eye tf {cfg.ros.ee_link} <- {cfg.ros.camera_frame}",
                                    STARTUP_TIMEOUT_S, clock)
    robot_mover = build_mover(node, cfg, T_ee_cam)
    planned = cfg.motion.route in ("sweep", "base_sweep")
    if (planned or cfg.park.enabled) and not hasattr(robot_mover, "move_joints"):
        raise RuntimeError("planned routes and parking need ros.mover: move_group")

    parker, before_views = None, None
    if cfg.park.enabled:
        parker = JointParker(robot_mover, cfg.park.joints)
        if cfg.park.wait_for_enter:
            before_views = lambda: input("\nArm parked, route planned. Place the plant, then press Enter... ")
        # Park before the obstacle exists: the arm may start (home pose) inside it.
        if not parker.park():
            raise RuntimeError("could not move to the park pose")
    obstacle = build_obstacle(node, cfg, poses, clock)

    def scan() -> Path:
        route = None
        if planned:
            fk = build_camera_fk(node, cfg, poses, clock, T_ee_cam)
            route = plan_configured_route(node, cfg, T_ee_cam, current_arm_joints(cfg, joints, clock), fk)
            print_route(route, cfg, fk)
            if not route.steps:
                raise RuntimeError("no reachable views: nothing to scan")
            views, mover = list(route.steps), RouteMover(route, robot_mover)
        else:
            views, mover = hemisphere_views(cfg.views), RollSearchMover(robot_mover, cfg.motion.roll_candidates_deg)

        created = datetime.now()
        out_dir = Path(cfg.output_root) / scan_dir_name(cfg.plant_id, created)
        writer = DatasetWriter(out_dir, intrinsics, Cv2ImageWriter(), metadata=scan_metadata(cfg, created))
        if route is not None:  # failure indices in the summary refer to "order" here
            gap_paths = {i for i, p in enumerate(cfg.motion.base_sweep.paths) if p.gap_fill} \
                if cfg.motion.route == "base_sweep" else set()
            writer.add_metadata("route", [{"order": i, "view_index": s.view_index, "ring": s.ring,
                                           "path": s.path, "capture": s.capture,
                                           "off_centre": s.capture and s.path in gap_paths}
                                          for i, s in enumerate(route.steps)])
            # views from gap-filling paths: aimed less well (up to MAX_AXIS_MISS_GAP_M beside the plant axis)
            writer.add_metadata("off_centre_views", [s.view_index for s in route.steps
                                                     if s.capture and s.path in gap_paths])
            writer.add_metadata("unreachable_views", list(route.unreachable))

        capturer = FrameCapturer(images, poses, joints, clock, cfg.capture)
        summary = ScanSession(mover, capturer, writer, clock, parker=parker, before_views=before_views,
                              stop_after_failed_captures=cfg.capture.stop_after_failed_views,
                              min_image_change=cfg.capture.min_image_change,
                              min_move_rad=cfg.capture.min_move_rad).run(views)
        if route is not None:
            summary.planned += len(route.unreachable)
        writer.finalize(summary)
        node.get_logger().info(
            f"captured {summary.captured}/{summary.planned} views in {summary.total_time_s:.1f} s -> {out_dir}")
        if summary.stopped:
            node.get_logger().error(
                f"scan stopped early: {summary.stopped}\n  The arm was NOT parked. Check the arm, the camera and "
                f"its cable, then park with --park (from side B that move goes straight across, around the plant cylinder).")
        return out_dir

    return with_obstacle(obstacle, scan)


def init_ros_keeping_ctrl_c() -> None:
    """Start rclpy without its own Ctrl+C handler. Ctrl+C then raises
    KeyboardInterrupt in the scan instead of shutting ROS down first, so the
    session can still drive the arm back to its park pose."""
    try:
        from rclpy.signals import SignalHandlerOptions

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):  # older rclpy without this option
        rclpy.init()


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.plan_only:
        print_plan(cfg)
        return

    init_ros_keeping_ctrl_c()
    node = Node("plant_scan")
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)  # callbacks run here
    spinner.start()
    try:
        if args.print_joints:
            print_joints(node, cfg)
        elif args.goto_joints:
            goto_joints(node, cfg, parse_joint_assignments(args.goto_joints))
        elif args.set_sim_joints:
            from .simulated_arm import set_simulated_joints

            joints = parse_joint_assignments(args.set_sim_joints)
            unknown = set(joints) - set(cfg.ros.arm_joints)
            if unknown:
                raise ValueError(f"--set-sim-joints: joint(s) not in the arm: {sorted(unknown)}")
            set_simulated_joints(node, joints, args.arm_port)
            print("simulated arm set")
        elif args.auto_aim:
            run_auto_aim(node, cfg, parse_joint_assignments(args.from_joints) if args.from_joints else None, args.apply,
                         parse_target(args.target), args.vary.split(",") if args.vary else None,
                         args.global_search, args.samples, parse_try_limits(args.try_limits))
        elif args.aim:
            show_aim(node, cfg)
        elif args.plan_route:
            plan_route_only(node, cfg)
        elif args.park:
            if not cfg.park.joints:
                raise RuntimeError("no park.joints in the config")
            goto_joints(node, cfg, dict(cfg.park.joints))
        elif args.reach_table:
            reach_table(node, cfg)
        elif args.reach_map:
            reach_map(node, cfg)
        elif args.check_reach:
            check_reach(node, cfg)
        else:
            run_scan(node, cfg)
    finally:
        # Stop the spinning thread before tearing ROS down: shutting down while it still runs
        # aborted the process ("terminate called without an active exception", exit code 134)
        # after the work was done.
        executor.shutdown(timeout_sec=2.0)
        spinner.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
