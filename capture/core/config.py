"""Scan configuration loaded from YAML or JSON.

A single generic builder turns nested dictionaries into the frozen
dataclasses used by the core, rejecting unknown keys so a typo in the config
file fails loudly instead of silently using a default.
"""

from __future__ import annotations

import dataclasses
import json
import typing
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .capture import CaptureSettings
from .views import HemisphereSpec


@dataclass(frozen=True)
class RosSettings:
    base_frame: str = "base_link"  # world frame for all poses
    camera_frame: str = "camera_optical_frame"  # must be the OPTICAL frame
    ee_link: str = "link6_flange"  # link MoveIt moves; hand–eye is ee_link → camera_frame
    planning_group: str = "arm"
    image_topic: str = "/camera/image_raw"
    camera_info_topic: str = "/camera/camera_info"
    joint_states_topic: str = "/joint_states"
    tf_timeout_s: float = 0.5
    mover: str = "move_group"  # "move_group" (action to a running move_group) or "moveit_py"
    arm_joints: tuple[str, ...] = ()  # joints of planning_group; enables IK + joint goals (move_group mover)
    ik_attempts: int = 10  # first from the current state, the rest from random seeds
    ik_timeout_s: float = 0.05

    def __post_init__(self) -> None:
        if self.mover not in ("move_group", "moveit_py"):
            raise ValueError(f"ros.mover must be 'move_group' or 'moveit_py', got {self.mover!r}")


@dataclass(frozen=True)
class MotionSettings:
    roll_candidates_deg: tuple[float, ...] = (0.0, 90.0, -90.0, 180.0)
    route: str = "sweep"  # "sweep": plan all joint configurations first (see core/route.py); "direct": IK per view
    sweep_joint: str = ""  # joint the route sweeps around the plant; empty = first of ros.arm_joints
    max_joint_step_rad: float = 1.2  # warn about planned moves where one joint turns more than this

    def __post_init__(self) -> None:
        if self.route not in ("sweep", "direct"):
            raise ValueError(f"motion.route must be 'sweep' or 'direct', got {self.route!r}")


@dataclass(frozen=True)
class ObstacleSettings:
    """The plant as a vertical cylinder in MoveIt's planning scene, so motions
    go around it and views that would put the arm inside it are rejected."""

    enabled: bool = False
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)  # cylinder centre in ros.base_frame (m)
    radius: float = 0.18
    height: float = 0.30
    planning_frame: str = "base_link"  # a link of the robot model; the obstacle is stored relative to it

    def __post_init__(self) -> None:
        if self.radius <= 0 or self.height <= 0:
            raise ValueError("obstacle radius and height must be positive")


@dataclass(frozen=True)
class ParkSettings:
    """Safe joint configuration used before and after every scan."""

    enabled: bool = False
    joints: Mapping[str, float] = field(default_factory=dict)  # joint name -> radians
    wait_for_enter: bool = True  # after parking: pause so the plant can be placed

    def __post_init__(self) -> None:
        if self.enabled and not self.joints:
            raise ValueError("park.enabled needs park.joints")


@dataclass(frozen=True)
class ScanConfig:
    output_root: str
    plant_id: str
    views: HemisphereSpec
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    ros: RosSettings = field(default_factory=RosSettings)
    motion: MotionSettings = field(default_factory=MotionSettings)
    park: ParkSettings = field(default_factory=ParkSettings)
    obstacle: ObstacleSettings = field(default_factory=ObstacleSettings)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.motion.sweep_joint and self.ros.arm_joints and self.motion.sweep_joint not in self.ros.arm_joints:
            raise ValueError(f"motion.sweep_joint {self.motion.sweep_joint!r} is not in ros.arm_joints")
        if self.park.enabled and self.ros.arm_joints:
            unknown = set(self.park.joints) - set(self.ros.arm_joints)
            if unknown:
                raise ValueError(f"park.joints has joint(s) not in ros.arm_joints: {sorted(unknown)}")


def build_dataclass(cls: type, data: Mapping[str, Any], path: str = ""):
    """Recursively construct dataclass `cls` from a mapping."""
    if not isinstance(data, Mapping):
        raise TypeError(f"{path or cls.__name__}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"{path or cls.__name__}: unknown key(s) {sorted(unknown)}")
    kwargs = {name: _convert(hints[name], value, f"{path}.{name}".lstrip(".")) for name, value in data.items()}
    return cls(**kwargs)


def _convert(hint: Any, value: Any, path: str) -> Any:
    if dataclasses.is_dataclass(hint):
        return build_dataclass(hint, value, path)
    if isinstance(value, list):  # YAML/JSON lists → tuples (the dataclasses are frozen)
        return tuple(value)
    return value


def load_config(path: Path) -> ScanConfig:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml  # ships with ROS 2

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    return build_dataclass(ScanConfig, data)


def config_to_dict(cfg: Any) -> dict[str, Any]:
    """For storing the exact configuration of a scan in metadata.json."""
    return dataclasses.asdict(cfg)


def sweep_joint(cfg: ScanConfig) -> str:
    """The joint the route sweeps around the plant (default: the base joint)."""
    if cfg.motion.sweep_joint:
        return cfg.motion.sweep_joint
    if not cfg.ros.arm_joints:
        raise ValueError("the sweep route needs ros.arm_joints")
    return cfg.ros.arm_joints[0]


def scan_dir_name(plant_id: str, created: datetime) -> str:
    """Folder name for one scan, e.g. 'scan_2026-11-20T14-03-12_plant01'."""
    return f"scan_{created.strftime('%Y-%m-%dT%H-%M-%S')}_{plant_id}"


def scan_metadata(cfg: ScanConfig, created: datetime) -> dict[str, Any]:
    """Initial metadata.json content: who/what/when plus the full config."""
    return {
        "plant_id": cfg.plant_id,
        "created": created.isoformat(timespec="seconds"),
        "notes": cfg.notes,
        "config": config_to_dict(cfg),
    }
