"""Collision checks of joint configurations through move_group's
/check_state_validity service, against the current planning scene (the plant
cylinder included), without moving the arm."""

from __future__ import annotations

import time

from moveit_msgs.srv import GetStateValidity
from rclpy.node import Node


class StateValidityClient:
    def __init__(self, node: Node, planning_group: str) -> None:
        self._group = planning_group
        self._client = node.create_client(GetStateValidity, "check_state_validity")

    def wait_for_service(self, timeout_s: float) -> bool:
        return self._client.wait_for_service(timeout_sec=timeout_s)

    def check(self, joints: dict[str, float], wait_s: float = 2.0) -> tuple[bool, str]:
        """(valid, reason): reason names the colliding bodies, or why the check failed."""
        req = GetStateValidity.Request()
        req.group_name = self._group
        req.robot_state.is_diff = True
        req.robot_state.joint_state.name = list(joints)
        req.robot_state.joint_state.position = [float(v) for v in joints.values()]
        future = self._client.call_async(req)
        deadline = time.monotonic() + wait_s
        while not future.done():
            if time.monotonic() > deadline:
                return False, f"no answer from /check_state_validity within {wait_s:.1f} s"
            time.sleep(0.001)
        res = future.result()
        if res.valid:
            return True, ""
        pairs = sorted({" <-> ".join(sorted((c.contact_body_1, c.contact_body_2))) for c in res.contacts})
        if pairs:
            return False, "collision: " + ", ".join(pairs)
        if res.constraint_result:
            return False, "violates a constraint"
        return False, "invalid state (e.g. outside the robot model's joint limits)"
