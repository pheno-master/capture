# Capture

ROS 2 (Humble or Jazzy) Python package that moves the JetCobot through a static
hemisphere of camera poses, captures one image per pose with the camera pose
from forward kinematics, and writes a scan folder for the Go reconstruction
(`plantrecon`) and the COLMAP + 3DGS baseline. It also refines the recorded
poses from the scan's own images (see [Pose refinement](#pose-refinement)).

## Design

The package is split into a **ROS-free core** and **thin ROS adapters**.

```
capture/
  core/                  pure Python + numpy; fully unit-tested
    geometry.py          transforms, look_at, quaternions, hand–eye target
    model.py             data types (Intrinsics, CapturedFrame, FrameRecord, ScanSummary, ...)
    schema.py            the scan-folder format: file names, convention, atomic JSON I/O
    interfaces.py        Protocols: Clock, ImageSource, PoseSource, JointSource, Mover, FrameSink
    views.py             hemisphere view planning (condition A)
    capture.py           FrameCapturer: settle, fresh image, pose at image stamp, sync check
    motion.py            RollSearchMover: tries rolls about the optical axis
    session.py           ScanSession: move → capture → store, with timing
    dataset_writer.py    DatasetWriter (a FrameSink)
    dataset_reader.py    load_dataset
    image_io.py          ImageWriter protocol + OpenCV implementation
    config.py            YAML/JSON → frozen dataclasses (unknown keys rejected)
    calibration.py       intrinsics from a checkerboard scan (partial grids, k1 k2)
    feature_tracks.py    SIFT features, pairwise matching, union-find tracks
    pose_refinement.py   two-stage bundle adjustment of the recorded poses
    board_check.py       checkerboard-plane consistency check of a set of poses
  ros/                   adapters implementing the core Protocols
    image_source.py      Image + CameraInfo subscriptions
    tf_pose_source.py    camera pose from tf2 (FK + static hand–eye)
    joint_source.py      JointState subscription
    move_group_mover.py  MoveIt 2 motion via the MoveGroup action (default)
    moveit_mover.py      MoveIt 2 motion via moveit_py (optional)
    clock.py             ROS clock
    msg_conversions.py   message ↔ core types (no rclpy import, unit-tested)
    scan_node.py         composition root / entry point
  tools/
    export_colmap.py     scan folder → COLMAP text model with known poses
    calibrate.py         checkerboard scan → intrinsics_calibrated.json
    refine_poses.py      scan folder → poses_refined.json
    check_board.py       board-plane check of recorded or refined poses
    plot_views.py        plot of planned (config) or captured (scan) views
```

How the principles show up:

- **Single responsibility:** each class does one job (`FrameCapturer` only
  synchronises one frame, `ScanSession` only sequences steps,
  `DatasetWriter` only stores).
- **Open/closed:** new behaviour is added by wrapping, not editing, e.g.
  `RollSearchMover` wraps any `Mover`.
- **Liskov / interface segregation:** small Protocols with one or two methods;
  fakes and ROS adapters are interchangeable.
- **Dependency inversion:** the core depends only on `interfaces.py`;
  `scan_node.py` is the only place that creates ROS objects.
- **DRY:** the on-disk format lives only in `schema.py` (+ `model.py`
  `to_dict`/`from_dict`); all transform maths lives in `geometry.py`; the
  config loader is one generic function for every settings class.

## Conventions

Same as the Go side: metres; row-major 4×4; `T_world_cam` maps camera to
world; camera frame is the **optical** frame (+Z forward, +X right, +Y down);
quaternions are (x, y, z, w) in ROS order. Images are BGR uint8 (OpenCV).

A scan folder holds `intrinsics.json`, `poses.json`, `metadata.json` and the
frames. After calibration and refinement it also holds
`intrinsics_calibrated.json` (same format as `intrinsics.json`) and
`poses_refined.json` (same format as `poses.json`), so every reader of a scan
can use either.

## Requirements on the robot

- `robot_state_publisher` publishing the arm's tf tree.
- A **static transform** `ee_link → camera_optical_frame` from hand–eye
  calibration (e.g. `ros2 run tf2_ros static_transform_publisher ...`).
  If your camera driver publishes `camera_link`, add the fixed
  `camera_link → camera_optical_frame` rotation as well.
- The camera driver publishing `Image` and `CameraInfo` with a `plumb_bob`
  distortion model (from `camera_calibration`).
- A running `move_group` (e.g. the robot's `demo.launch.py`) for the default
  `ros.mover: move_group`. The optional `moveit_py` backend instead needs
  `moveit_py` and its parameters loaded via a launch file.

## Usage

```sh
colcon build --packages-select capture && source install/setup.bash
ros2 run capture scan --config src/capture/config/scan.yaml --plan-route
ros2 run capture scan --config src/capture/config/scan.yaml
ros2 run capture export_colmap /path/to/scan_dir /path/to/colmap/sparse/0
```

`scan.yaml` is the scan the robot runs, and the one the tests
check. It describes only the scan (half-rings, waypoints, plant cylinder, park
pose); the robot setup, joint limits and capture settings are set in code
(`RosSettings`, `JETCOBOT_JOINT_LIMITS`, `CaptureSettings`).

Then check the scan with the Go tool before anything else:

```sh
projcheck -data /path/to/scan_dir -bbox minx,miny,minz,maxx,maxy,maxz
```

The planned views of a config, or the captured views of a scan, can be plotted
(lengths in mm, writes `<out>.pdf` and `<out>.png`):

```sh
python -m capture.tools.plot_views --config src/capture/config/scan.yaml --out view_plan
python -m capture.tools.plot_views --scan /path/to/scan_dir --poses refined --out view_plan_scan
```

## Pose refinement

The recorded camera poses come from the forward kinematics of the arm, and are
off by up to tens of pixels (mostly a zero-point error of joint 6, about 44 deg).
`refine_poses` corrects them from the scan's own images, keeping the metric
scale of the recorded positions.

```sh
python -m capture.tools.calibrate checkerboard_scan --into scan_1 scan_2   # once per camera
python -m capture.tools.refine_poses /path/to/scan_dir       # writes scan_dir/poses_refined.json
python -m capture.tools.check_board scan_1 scan_2 scan_3 --poses refined
```

The intrinsics are fixed during the refinement and read from
`<scan_dir>/intrinsics_calibrated.json` (or `--intrinsics`). `--debug-dir`
also saves the feature tracks and the bundle-adjustment result, and `--tracks`
reuses saved tracks.

### Method

| Step | Module | What it does |
|---|---|---|
| Calibration | `capture.core.calibration` | A scan of the checkerboard (25 mm squares). The board overflows the image, so each frame gives its largest partial grid. Grids that miss a plane homography by 15 px or more are dropped, and the corner labelling is brought to one handedness. Pinhole with k1 and k2, then the worst view is dropped until every view is within 1.5 px. |
| Feature tracks | `capture.core.feature_tracks` | SIFT (5000 per image) in every frame, FLANN matching of all view pairs with ratio test 0.75, RANSAC fundamental matrix at 2 px (at least 15 inliers), pairwise matches linked into tracks with union-find. A track seen twice in one frame is dropped. |
| Camera model | `capture.core.pose_refinement` | `T_world_cam = T_recorded @ C_ring @ D_frame`. One 6-DOF correction per ring, since only the base turns within a ring. A small per-frame correction, held near the identity by a prior. |
| Stage 1 | | Ring corrections only, starting from the joint-6 rotation (`--ring-start-deg`, default -10, 5, -43). Three rounds, re-triangulating the points and removing outliers at 40, 15 and 6 px (and points closer than 5 cm). |
| Stage 2 | | Per-frame corrections with a prior of 1 deg and 5 mm, outliers above 6 px removed, solved again. |
| Solver | | scipy `least_squares` with a sparse Jacobian and Huber loss (2 px). |
| Check | `capture.core.board_check` | The taped-down checkerboard plane, found by PnP on a partial grid in every frame that sees it, must be the same in all frames and scans. |

The ring of each frame is read from the route in `metadata.json` (captured
steps, in order). Older scans without a route fall back to grouping frames by
the height of the recorded camera, which is constant within a base sweep.

Set `--ring-start-deg 0,0,0` once the servo zero points are recalibrated. A
start far from the truth (more than about 20 deg) can end in a wrong minimum.

### Results on the APW scans (15 Dec 2026)

Intrinsics from the checkerboard calibration (`checkerboard_calibration_scan`,
grid in 34 frames, 26 usable, 20 kept): fx 952.1, fy 950.6, cx 338.0,
cy 298.7, k1 -0.421, k2 0.194 (rms 0.31 px).

| | Scan 1 | Scan 2 | Scan 3 |
|---|---|---|---|
| Reprojection, recorded poses (median) | 35.7 px | 33.7 px | 32.5 px |
| Reprojection, refined (median / rms) | 0.79 / 1.27 px | 0.61 / 1.09 px | 0.83 / 1.32 px |
| Observations kept | 851 | 730 | 783 |
| Ring 0 correction | 44.2 deg | 44.2 deg | 43.8 deg |
| Ring 1 correction | 44.3 deg | 44.1 deg | 44.4 deg |
| Per-frame correction (median) | 0.23 deg, 1.8 mm | 0.21 deg, 2.0 mm | 0.21 deg, 2.1 mm |

| Check | Recorded poses | Refined poses |
|---|---|---|
| Board plane height between frames (range / std) | 22.9 / 10.5 mm | 4.2 / 1.7 mm |
| Board plane tilt between frames (median / max) | 5.4 / 7.7 deg | 1.2 / 1.6 deg |
| Board normal from vertical | 23.5 deg | 4.4 deg |
| Same view between scans (position / rotation, median) | 1.4 mm / 0.47 deg | 5.4 mm / 0.87 deg |

- The recorded poses repeat well between scans (1.4 mm) because the arm repeats
  the same wrong pose. The refined poses differ by a few mm and under 1 deg per
  view, and still fit features matched between scans to 1.6 px.
- The board plane is 0.747 m below the robot base. The board is found in 5
  frames over the three scans (small partial grids pass the PnP filter only there).
- A joint adjustment of all three scans with shared ring corrections was tried.
  It is ill-posed for the ring shift (one ring cannot separate a camera shift
  from a rotation) and diverged, so each scan is refined on its own.
- Scan 1 takes 41 s on a MacBook (tracks 7.7 s, bundle adjustment 33.6 s).

## Tests

The tests need only numpy, pytest and PyYAML (OpenCV and SciPy for the pose
refinement tests), not ROS:

```sh
python3 -m pytest test
```

## Things to check on the Jetson

- `MoveItMover._execute` (only with `ros.mover: moveit_py`): the
  `MoveItPy.execute` signature differs between MoveIt releases.
- `RosSettings` defaults (`ee_link`, `planning_group`, topics, frames) are
  placeholders: set them to your JetCobot's names in the YAML.
