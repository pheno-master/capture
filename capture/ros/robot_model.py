"""The robot model (URDF) as published by robot_state_publisher."""

from __future__ import annotations

import threading

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


def fetch_robot_description(node: Node, timeout_s: float = 5.0, topic: str = "/robot_description") -> str | None:
    """The URDF XML from the latched /robot_description topic, or None."""
    received: list[str] = []
    done = threading.Event()
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)

    def on_msg(msg: String) -> None:
        received.append(msg.data)
        done.set()

    sub = node.create_subscription(String, topic, on_msg, qos)
    done.wait(timeout_s)
    node.destroy_subscription(sub)
    return received[0] if received else None
