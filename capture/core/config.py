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
    ik_attempts: int = 10  # current/previous pose, then ik_fallback_seed, then random seeds
    ik_timeout_s: float = 0.05
    ik_fallback_seed: Mapping[str, float] = field(default_factory=dict)  # empty = home pose (all joints 0)
    model_frame: str = "base_link"  # a link of the robot model, used for forward kinematics (--auto-aim)
    joint_limit_rad: float = 2.65  # --auto-aim fallback for joints without a limit in the robot model
    # --auto-aim normally uses each joint's limits from the robot model (URDF). Tighter limits here, e.g.
    # {1_Joint: [-2.67, 2.67]} for a servo that cannot reach the model's limit, take precedence.
    joint_limits_rad: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mover not in ("move_group", "moveit_py"):
            raise ValueError(f"ros.mover must be 'move_group' or 'moveit_py', got {self.mover!r}")


@dataclass(frozen=True)
class PathAimSettings:
    """Where a path's camera should be, seen from the plant centre (unset = as the template)."""

    elevation_deg: float | None = None
    distance_m: float | None = None


@dataclass(frozen=True)
class SweepPathSettings:
    """One continuous sweep of the base joint (an entry of motion.base_sweep.paths)."""

    ring: int  # which ring the path belongs to (for the dataset metadata)
    joints: Mapping[str, float]  # the other joints (radians); the base joint is ignored
    min_deg: float = -95.0  # base joint range, unless azimuth_deg is given
    max_deg: float = 95.0
    views: int = 7
    # Refine `joints` (as a starting point, same arm configuration) until the camera sees the plant from here.
    aim: PathAimSettings = field(default_factory=PathAimSettings)
    # Plant directions to cover [lo, hi] (deg, counter-clockwise seen from above): sets the base joint
    # range instead of min_deg/max_deg.
    azimuth_deg: tuple[float, ...] = ()
    # Waypoints without images before the first / after the last view, e.g. to cross over the plant.
    # Each lists only the joints it changes (radians); the others keep their values.
    before: tuple[Mapping[str, float], ...] = ()
    after: tuple[Mapping[str, float], ...] = ()
    # Narrower joint ranges for the aim search of this path, e.g. {3_Joint: [-1.55, 0.0]} keeps the
    # elbow bent the same way as on the other paths, so the arm never flips it between rings.
    limits: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.min_deg < self.max_deg:
            raise ValueError("a sweep path needs min_deg < max_deg")
        for j, r in self.limits.items():
            if len(r) != 2 or not r[0] < r[1]:
                raise ValueError(f"a sweep path's limits for {j} must be [lo, hi] with lo < hi")
        if self.views < 1:
            raise ValueError("a sweep path needs at least one view")
        if self.azimuth_deg and (len(self.azimuth_deg) != 2 or not self.azimuth_deg[0] < self.azimuth_deg[1]
                                 or self.azimuth_deg[1] - self.azimuth_deg[0] >= 360):
            raise ValueError("a sweep path's azimuth_deg must be [lo, hi] with lo < hi, less than 360 apart")


@dataclass(frozen=True)
class BaseSweepSettings:
    """Rings made by turning only the base joint (motion.route: base_sweep).
    Each ring is one pose of the other joints, with the camera looking at the
    plant; the plant must stand centred on the base joint's axis."""

    # Either full-range rings (one joint template each) ...
    rings: tuple[Mapping[str, float], ...] = ()  # one joint template per ring (radians; sweep joint ignored)
    views_per_ring: tuple[int, ...] = ()  # one count per ring; empty = 12 each
    min_deg: float = -150.0  # sweep range of the base joint (JetCobot joints: -153..+153)
    max_deg: float = 150.0
    # ... or explicit paths, e.g. two half-rings per ring in mirrored arm configurations.
    paths: tuple[SweepPathSettings, ...] = ()
    transit_via_park: bool = True  # move to the park pose between paths (needs park.enabled)

    def __post_init__(self) -> None:
        if self.rings and self.paths:
            raise ValueError("motion.base_sweep: use either rings or paths, not both")
        if self.views_per_ring and len(self.views_per_ring) != len(self.rings):
            raise ValueError("motion.base_sweep.views_per_ring needs one value per ring")
        if not self.min_deg < self.max_deg:
            raise ValueError("motion.base_sweep needs min_deg < max_deg")

    def counts(self) -> tuple[int, ...]:
        return self.views_per_ring or (12,) * len(self.rings)


@dataclass(frozen=True)
class MotionSettings:
    roll_candidates_deg: tuple[float, ...] = (0.0, 90.0, -90.0, 180.0)
    route: str = "sweep"  # "sweep": IK-planned route; "base_sweep": turn only the base joint; "direct": IK per view
    sweep_joint: str = ""  # joint the route sweeps around the plant; empty = first of ros.arm_joints
    max_joint_step_rad: float = 1.2  # warn about planned moves where one joint turns more than this
    base_sweep: BaseSweepSettings = field(default_factory=BaseSweepSettings)

    def __post_init__(self) -> None:
        if self.route not in ("sweep", "base_sweep", "direct"):
            raise ValueError(f"motion.route must be 'sweep', 'base_sweep' or 'direct', got {self.route!r}")
        if self.route == "base_sweep" and not (self.base_sweep.rings or self.base_sweep.paths):
            raise ValueError("motion.route: base_sweep needs motion.base_sweep.rings or .paths")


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
        if self.motion.route == "base_sweep" and self.ros.arm_joints:
            b = self.motion.base_sweep
            templates = [(f"rings[{i}]", r) for i, r in enumerate(b.rings)]
            templates += [(f"paths[{i}].joints", p.joints) for i, p in enumerate(b.paths)]
            for i, p in enumerate(b.paths):
                templates += [(f"paths[{i}].before[{k}]", w) for k, w in enumerate(p.before)]
                templates += [(f"paths[{i}].after[{k}]", w) for k, w in enumerate(p.after)]
                templates.append((f"paths[{i}].limits", p.limits))
            for where, joints in templates:
                unknown = set(joints) - set(self.ros.arm_joints)
                if unknown:
                    raise ValueError(f"motion.base_sweep.{where} has joint(s) not in ros.arm_joints: {sorted(unknown)}")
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
    args = typing.get_args(hint)
    if typing.get_origin(hint) is tuple and len(args) == 2 and args[1] is Ellipsis and dataclasses.is_dataclass(args[0]):
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{path}: expected a list")
        return tuple(build_dataclass(args[0], v, f"{path}[{i}]") for i, v in enumerate(value))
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
