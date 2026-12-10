"""Parking the arm in a fixed, known-safe joint configuration before and after
a scan, so the arm never starts from (or ends in) a pose inside the plant."""

from __future__ import annotations

from typing import Mapping, Protocol


class JointMover(Protocol):
    def move_joints(self, joints: Mapping[str, float]) -> bool:
        """Move to the given joint positions (radians). Blocks until done."""


class JointParker:
    """Implements Parker by moving to fixed joint positions."""

    def __init__(self, mover: JointMover, joints: Mapping[str, float]) -> None:
        if not joints:
            raise ValueError("park pose needs at least one joint")
        self._mover = mover
        self._joints = dict(joints)

    def park(self) -> bool:
        return self._mover.move_joints(self._joints)


def parse_joint_assignments(text: str) -> dict[str, float]:
    """'joint1=0.5, joint2=-1.2' -> {'joint1': 0.5, 'joint2': -1.2}."""
    joints: dict[str, float] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, sep, value = item.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"expected name=value, got {item!r}")
        joints[name.strip()] = float(value)
    if not joints:
        raise ValueError("no joints given")
    return joints
