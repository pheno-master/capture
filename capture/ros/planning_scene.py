"""The plant as a collision object in move_group's planning scene, added and
removed through the ApplyPlanningScene service (move_group's
ApplyPlanningSceneService capability)."""

from __future__ import annotations

import time

import numpy as np
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

from .msg_conversions import matrix_to_pose_fields

OBJECT_ID = "plant"


class PlanningSceneObstacle:
    """A vertical cylinder. The pose is given in the planning frame (a robot
    model link), so MoveIt never has to resolve a frame that exists only in tf."""

    def __init__(self, node: Node, planning_frame: str, T_planning_cylinder: np.ndarray,
                 radius: float, height: float) -> None:
        self._node = node
        self._frame = planning_frame
        self._T = T_planning_cylinder
        self._radius = radius
        self._height = height
        self._client = node.create_client(ApplyPlanningScene, "apply_planning_scene")

    def wait_for_service(self, timeout_s: float) -> bool:
        return self._client.wait_for_service(timeout_sec=timeout_s)

    def add(self) -> bool:
        obj = self._object(CollisionObject.ADD)
        fields = matrix_to_pose_fields(self._T)
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = fields["position"]
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = fields["orientation"]
        # SolidPrimitive.CYLINDER dimensions are [height, radius], axis along the pose's z
        obj.primitives = [SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[self._height, self._radius])]
        obj.primitive_poses = [pose]
        return self._apply(obj)

    def remove(self) -> bool:
        return self._apply(self._object(CollisionObject.REMOVE))

    def _object(self, operation: int) -> CollisionObject:
        obj = CollisionObject()
        obj.id = OBJECT_ID
        obj.header.frame_id = self._frame
        obj.operation = operation
        return obj

    def _apply(self, obj: CollisionObject, wait_s: float = 5.0) -> bool:
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = [obj]
        future = self._client.call_async(ApplyPlanningScene.Request(scene=scene))
        deadline = time.monotonic() + wait_s
        while not future.done():
            if time.monotonic() > deadline:
                self._node.get_logger().warning("apply_planning_scene did not answer")
                return False
            time.sleep(0.01)
        ok = bool(future.result().success)
        if not ok:
            self._node.get_logger().warning("move_group rejected the planning scene change")
        return ok
