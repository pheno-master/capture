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


# The JetCobot as set up for scanning: arm hanging from the ceiling, camera on the gripper, ROS 2 Humble
# with MoveIt's demo.launch.py, usb_cam, and start_robot.sh publishing scan_world.
JETCOBOT_ARM_JOINTS = ("1_Joint", "2_Joint", "3_Joint", "4_Joint", "5_Joint", "6_Joint")
# Hard joint limits (rad): a little inside pymycobot's limits for the MyCobot 280 (robot_limit.json:
# +-168, +-135, +-150, +-145, +-165, +-180 deg). pymycobot, which the driver uses, rejects a whole command
# with any joint beyond its limit, so the real arm then keeps its last pose. The robot model MoveIt plans
# with is tighter for 2-4 and 6 (+-1.57 rad); the tightest limit that applies is used (limits.combine_limits).
JETCOBOT_JOINT_LIMITS = {"1_Joint": (-2.90, 2.90),
                         "2_Joint": (-2.25, 2.25),
                         "3_Joint": (-2.50, 2.50),
                         "4_Joint": (-2.40, 2.40),
                         "5_Joint": (-2.85, 2.85),
                         "6_Joint": (-3.00, 3.00)}
# The camera cable, not the servo, sets how far the wrist roll may turn: at -1.38 rad (-79 deg) it pulled
# the camera's USB out; 0..1.5 rad has run without trouble. Change this only after re-routing the cable.
JETCOBOT_CABLE_LIMITS = {"6_Joint": (0.0, 1.5)}
# Moves between rings and through the crossing are split into one move per group, in this order: the
# real JetCobot refused a move into side B that changed all six joints at once, and took the same move one
# joint at a time. Shoulder and elbow move together: apart, the forearm can swing into poses no waypoint
# was designed for (e.g. up into the ceiling).
JETCOBOT_MOVE_GROUPS = (("1_Joint",), ("2_Joint", "3_Joint"), ("4_Joint",), ("6_Joint",), ("5_Joint",))
# Joints whose bend direction (sign) an aim search keeps from its starting pose, so the elbow is never
# flipped over by a search; flips happen only where the config's waypoints put them.
JETCOBOT_KEEP_BEND = ("3_Joint",)


@dataclass(frozen=True)
class RosSettings:
    """How to reach the robot and camera. The defaults are the JetCobot setup, so a scan config
    normally has no ros: section; a key given there overrides the default."""

    base_frame: str = "scan_world"  # world frame for all poses (z up, below the ceiling mount)
    camera_frame: str = "camera_optical_frame"  # must be the OPTICAL frame
    ee_link: str = "6_Link"  # link MoveIt moves; hand–eye is ee_link → camera_frame
    planning_group: str = "arm_group"
    image_topic: str = "/image_raw"  # usb_cam
    camera_info_topic: str = "/camera_info"
    joint_states_topic: str = "/joint_states"
    tf_timeout_s: float = 0.5
    mover: str = "move_group"  # "move_group" (action to a running move_group) or "moveit_py"
    arm_joints: tuple[str, ...] = JETCOBOT_ARM_JOINTS  # joints of planning_group; enables IK + joint goals
    ik_attempts: int = 10  # current/previous pose, then ik_fallback_seed, then random seeds
    ik_timeout_s: float = 0.05
    ik_fallback_seed: Mapping[str, float] = field(default_factory=dict)  # empty = home pose (all joints 0)
    model_frame: str = "base_link"  # a link of the robot model, used for forward kinematics
    joint_limit_rad: float = 1.5  # fallback for joints in neither joint_limits_rad nor the robot model
    # Limits used for planning and checking; joints not listed here use the robot model's limits.
    joint_limits_rad: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(JETCOBOT_JOINT_LIMITS))
    # The camera cable's safe range; combined with the hard limits and the robot model's (tightest wins).
    cable_limits_rad: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(JETCOBOT_CABLE_LIMITS))
    keep_bend: tuple[str, ...] = JETCOBOT_KEEP_BEND  # aim searches keep these joints' sign from the start pose
    move_groups: tuple[tuple[str, ...], ...] = JETCOBOT_MOVE_GROUPS  # transits move one group at a time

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
    # Fills a gap the other paths leave and cannot aim as well (side B: its wrist stops at 165 deg): its
    # views get looser aiming limits (set in code) and are marked as off-centre in the scan data.
    gap_fill: bool = False

    def __post_init__(self) -> None:
        if not self.min_deg < self.max_deg:
            raise ValueError("a sweep path needs min_deg < max_deg")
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
