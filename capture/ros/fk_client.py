"""Forward kinematics through move_group's /compute_fk service: the pose of a
link for given joint positions, without moving the arm."""

from __future__ import annotations

import time

import numpy as np
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import GetPositionFK
from rclpy.node import Node

from ..core.geometry import make_transform, quat_to_matrix


class FkClient:
    def __init__(self, node: Node, link: str, frame: str) -> None:
        self._link = link
        self._frame = frame  # a robot model link (e.g. base_link), so no tf lookup is needed in move_group
        self._client = node.create_client(GetPositionFK, "compute_fk")
        self.last_error = ""  # why the last pose() call returned None

    def wait_for_service(self, timeout_s: float) -> bool:
        return self._client.wait_for_service(timeout_sec=timeout_s)

    def wait_until_answering(self, joints: dict[str, float], timeout_s: float) -> bool:
        """Call FK until move_group answers it (right after start-up the
        service exists before move_group can answer)."""
        deadline = time.monotonic() + timeout_s
        while True:
            if self.pose(joints, wait_s=min(5.0, max(0.5, deadline - time.monotonic()))) is not None:
                return True
            if time.monotonic() > deadline:
                return False
            time.sleep(0.5)

    def pose(self, joints: dict[str, float], wait_s: float = 2.0) -> np.ndarray | None:
        """T_frame_link for these joint positions, or None on failure."""
        req = GetPositionFK.Request()
        req.header.frame_id = self._frame
        req.fk_link_names = [self._link]
        req.robot_state.is_diff = True
        req.robot_state.joint_state.name = list(joints)
        req.robot_state.joint_state.position = [float(v) for v in joints.values()]
        future = self._client.call_async(req)
        deadline = time.monotonic() + wait_s
        while not future.done():
            if time.monotonic() > deadline:
                self.last_error = f"no answer from /compute_fk within {wait_s:.1f} s"
                return None
            time.sleep(0.001)
        res = future.result()
        if res.error_code.val != MoveItErrorCodes.SUCCESS or not res.pose_stamped:
            self.last_error = f"/compute_fk failed with MoveIt error code {res.error_code.val}"
            return None
        self.last_error = ""
        p = res.pose_stamped[0].pose
        return make_transform(quat_to_matrix(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w),
                              np.array([p.position.x, p.position.y, p.position.z]))
