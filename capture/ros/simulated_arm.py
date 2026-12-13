"""Put MoveIt's SIMULATED arm at given joint positions, without planning.

MoveIt's demo.launch.py runs the JetCobot as a simulated arm; a driver copies
its joints to the real servos. At start-up the simulated arm must first be put
where the real arm is, or the driver makes the real arm jump. That is not a
planning problem (nothing real moves yet), so the joints go straight to the
simulated arm's trajectory controller: no planning, no collision check.

Because nothing checks that motion, it is refused while any program holds the
arm's serial port (i.e. while a driver could pass it on to the real arm).
"""

from __future__ import annotations

import subprocess
import time

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient, get_action_names_and_types
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectoryPoint


def port_in_use(port: str) -> bool:
    """True if any process has `port` open (fuser exits 0 then)."""
    try:
        return subprocess.run(["fuser", port], capture_output=True).returncode == 0
    except FileNotFoundError:  # no fuser: cannot tell, so assume it is in use
        return True


def find_trajectory_action(node: Node, timeout_s: float = 10.0) -> str | None:
    """Name of the simulated arm's FollowJointTrajectory action, e.g.
    /arm_group_controller/follow_joint_trajectory."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for name, types in get_action_names_and_types(node):
            if "control_msgs/action/FollowJointTrajectory" in types:
                return name
        time.sleep(0.5)
    return None


def set_simulated_joints(node: Node, joints: dict[str, float], port: str,
                         duration_s: float = 1.0, timeout_s: float = 15.0) -> None:
    """Move only the simulated arm to `joints`; raises if that is not possible or not safe."""
    if port_in_use(port):
        raise RuntimeError(f"refused: a program holds {port}, so a driver could pass this unplanned move on "
                           "to the real arm. This is only for start-up, before the driver runs.")
    name = find_trajectory_action(node)
    if name is None:
        raise RuntimeError("no FollowJointTrajectory action found: is demo.launch.py (MoveIt) running?")
    client = ActionClient(node, FollowJointTrajectory, name)
    if not client.wait_for_server(timeout_sec=timeout_s):
        raise RuntimeError(f"{name} does not answer")

    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(joints)
    point = JointTrajectoryPoint()
    point.positions = [float(v) for v in joints.values()]
    point.time_from_start = Duration(sec=int(duration_s), nanosec=int((duration_s % 1) * 1e9))
    goal.trajectory.points = [point]

    sent = client.send_goal_async(goal)
    handle = _wait(sent, timeout_s, "sending the joints")
    if not handle.accepted:
        raise RuntimeError(f"{name} rejected the joints")
    result = _wait(handle.get_result_async(), timeout_s + duration_s, "the simulated arm to get there").result
    if result.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
        raise RuntimeError(f"{name} failed with error code {result.error_code}: {result.error_string}")


def _wait(future, timeout_s: float, what: str):
    deadline = time.monotonic() + timeout_s
    while not future.done():
        if time.monotonic() > deadline:
            raise RuntimeError(f"timed out waiting for {what}")
        time.sleep(0.01)
    return future.result()
