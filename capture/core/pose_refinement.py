"""Bundle adjustment of one scan's camera poses, starting from the recorded robot poses.

Camera model:

    T_world_cam(frame) = T_world_cam_recorded(frame) @ C_ring @ D_frame

C_ring is one rigid correction per ring. Within a ring only the base joint
turns, so a zero-point error of any other joint, or of the camera mount, acts
as the same fixed transform for every frame of the ring. D_frame is a small
per-frame correction, held near the identity by a prior. The translations stay
anchored to the recorded positions, so the result keeps the metric scale of the
forward kinematics. Intrinsics and distortion are fixed (checkerboard calibration).

Stage 1 estimates the ring corrections and re-triangulates the points in every
round, removing outliers with a threshold that tightens step by step, since the
first points come from still-wrong poses. Stage 2 adds the per-frame corrections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .dataset_reader import Dataset
from .feature_tracks import Tracks
from .model import FrameRecord, Intrinsics


@dataclass(frozen=True)
class RefinementSettings:
    # Starting rotation of every ring correction (rotation vector, degrees). The APW scans had the
    # wrist-roll (joint 6) zero point about 44 deg off, found from an epipolar fit. Set to (0, 0, 0)
    # once the servo zero points are recalibrated.
    ring_start_deg: tuple[float, float, float] = (-10.0, 5.0, -43.0)
    robust_scale_px: float = 2.0                              # Huber loss scale
    outlier_steps_px: tuple[float, ...] = (40.0, 15.0, 6.0)   # stage-1 rounds, loosest first
    final_outlier_px: float = 6.0                             # stage-2 outlier threshold
    frame_prior_deg: float = 1.0                              # one sigma of the per-frame prior
    frame_prior_mm: float = 5.0
    min_depth_m: float = 0.05                                 # points closer than this are dropped
    max_evaluations: int = 600


@dataclass(frozen=True)
class RefinementResult:
    cameras: np.ndarray          # (frames, 4, 4) refined T_world_cam
    points: np.ndarray           # (tracks, 3) triangulated points
    point_rgb: np.ndarray        # (tracks, 3) mean color
    ring_params: np.ndarray      # (rings, 6) rotation vector [rad] + translation [m]
    frame_params: np.ndarray     # (frames, 6)
    residuals_px: np.ndarray     # final reprojection error per kept observation
    obs_frame: np.ndarray
    obs_track: np.ndarray
    stages: list[tuple[str, float, float]] = field(default_factory=list)   # (label, median px, rms px)


def pose_matrix(params6: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(params6[:3]).as_matrix()
    T[:3, 3] = params6[3:6]
    return T


def ring_indices(dataset: Dataset, z_tolerance_m: float = 0.005) -> np.ndarray:
    """Ring index of every captured frame.

    Taken from the route in metadata.json (captured steps, in order). Without a
    route, frames are grouped by the height of their recorded camera position,
    which is constant within a base sweep."""
    route = dataset.metadata.get("route") if isinstance(dataset.metadata, Mapping) else None
    if route:
        rings = [int(step["ring"]) for step in route if step.get("capture")]
        if len(rings) == len(dataset.frames):
            return np.array(rings)
    heights = [float(np.asarray(f.T_world_cam)[2, 3]) for f in dataset.frames]
    levels: list[float] = []
    out = []
    for z in heights:
        for i, level in enumerate(levels):
            if abs(z - level) <= z_tolerance_m:
                out.append(i)
                break
        else:
            levels.append(z)
            out.append(len(levels) - 1)
    return np.array(out)


class Problem:
    """Observations in normalized (undistorted) image coordinates and the recorded poses."""

    def __init__(self, recorded: np.ndarray, rings: np.ndarray, obs_frame: np.ndarray, obs_track: np.ndarray,
                 obs_norm: np.ndarray, focal_px: float):
        self.recorded = recorded
        self.rings = rings
        self.n_rings = int(rings.max()) + 1
        self.obs_frame = obs_frame
        self.obs_track = obs_track
        self.obs_norm = obs_norm
        self.focal_px = focal_px
        self.n_frames = len(recorded)
        self.n_points = int(obs_track.max()) + 1

    def cameras(self, ring_params: np.ndarray, frame_params: np.ndarray | None) -> np.ndarray:
        out = []
        for i, T in enumerate(self.recorded):
            Tc = T @ pose_matrix(ring_params[self.rings[i]])
            if frame_params is not None:
                Tc = Tc @ pose_matrix(frame_params[i])
            out.append(Tc)
        return np.array(out)

    def reprojection(self, cams: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel residuals (n, 2) and point depths (n,) for every observation."""
        T = cams[self.obs_frame]
        R, C = T[:, :3, :3], T[:, :3, 3]
        Xc = np.einsum("nji,nj->ni", R, points[self.obs_track] - C)    # R^T (X - C)
        xy = Xc[:, :2] / Xc[:, 2:3]
        return (xy - self.obs_norm) * self.focal_px, Xc[:, 2]

    def subset(self, selected: np.ndarray) -> "Problem":
        _, relabel = np.unique(self.obs_track[selected], return_inverse=True)
        return Problem(self.recorded, self.rings, self.obs_frame[selected], relabel, self.obs_norm[selected], self.focal_px)


def triangulate(problem: Problem, cams: np.ndarray) -> np.ndarray:
    """Linear (DLT) triangulation of every track from the given cameras."""
    points = np.zeros((problem.n_points, 3))
    world_to_cam = np.linalg.inv(cams)[:, :3]
    order = np.argsort(problem.obs_track, kind="stable")
    tracks = problem.obs_track[order]
    starts = np.r_[0, np.flatnonzero(np.diff(tracks)) + 1, len(tracks)]
    for s, e in zip(starts[:-1], starts[1:]):
        rows = []
        for o in order[s:e]:
            W = world_to_cam[problem.obs_frame[o]]
            x, y = problem.obs_norm[o]
            rows += [x * W[2] - W[0], y * W[2] - W[1]]
        X = np.linalg.svd(np.array(rows))[2][-1]
        if abs(X[3]) > 1e-12:
            points[tracks[s]] = X[:3] / X[3]
    return points


def _stats(problem: Problem, cams: np.ndarray, points: np.ndarray) -> np.ndarray:
    res, _ = problem.reprojection(cams, points)
    return np.linalg.norm(res, axis=1)


def _keep(problem: Problem, mask: np.ndarray) -> tuple[Problem, np.ndarray]:
    """Keep the masked observations of tracks that are still seen at least twice."""
    _, new_tracks = np.unique(problem.obs_track[mask], return_inverse=True)
    still_seen = (np.bincount(new_tracks) >= 2)[new_tracks]
    selected = np.flatnonzero(mask)[still_seen]
    return problem.subset(selected), selected


def _solve_rings(problem: Problem, ring_params: np.ndarray, points: np.ndarray,
                 settings: RefinementSettings) -> tuple[np.ndarray, np.ndarray]:
    n_ring = 6 * problem.n_rings

    def unpack(x):
        return x[:n_ring].reshape(-1, 6), x[n_ring:].reshape(-1, 3)

    def fun(x):
        r, p = unpack(x)
        return problem.reprojection(problem.cameras(r, None), p)[0].ravel()

    sparsity = lil_matrix((2 * len(problem.obs_frame), n_ring + 3 * problem.n_points), dtype=int)
    for o, (f, t) in enumerate(zip(problem.obs_frame, problem.obs_track)):
        ring = problem.rings[f]
        for k in (0, 1):
            sparsity[2 * o + k, 6 * ring:6 * ring + 6] = 1
            sparsity[2 * o + k, n_ring + 3 * t:n_ring + 3 * t + 3] = 1
    x0 = np.r_[ring_params.ravel(), points.ravel()]
    sol = least_squares(fun, x0, jac_sparsity=sparsity, loss="huber", f_scale=settings.robust_scale_px,
                        max_nfev=settings.max_evaluations)
    return unpack(sol.x)


def _solve_frames(problem: Problem, ring_params: np.ndarray, frame_params: np.ndarray, points: np.ndarray,
                  settings: RefinementSettings) -> tuple[np.ndarray, np.ndarray]:
    n_cam = 6 * problem.n_frames
    prior_weight = np.r_[np.full(3, 1 / np.radians(settings.frame_prior_deg)),
                         np.full(3, 1 / (settings.frame_prior_mm / 1000))]

    def unpack(x):
        return x[:n_cam].reshape(-1, 6), x[n_cam:].reshape(-1, 3)

    def fun(x):
        f, p = unpack(x)
        res = problem.reprojection(problem.cameras(ring_params, f), p)[0]
        return np.r_[res.ravel(), (f * prior_weight).ravel()]   # prior in units of one sigma

    m = 2 * len(problem.obs_frame)
    sparsity = lil_matrix((m + n_cam, n_cam + 3 * problem.n_points), dtype=int)
    for o, (f, t) in enumerate(zip(problem.obs_frame, problem.obs_track)):
        for k in (0, 1):
            sparsity[2 * o + k, 6 * f:6 * f + 6] = 1
            sparsity[2 * o + k, n_cam + 3 * t:n_cam + 3 * t + 3] = 1
    for i in range(n_cam):
        sparsity[m + i, i] = 1
    x0 = np.r_[frame_params.ravel(), points.ravel()]
    sol = least_squares(fun, x0, jac_sparsity=sparsity, loss="huber", f_scale=settings.robust_scale_px,
                        max_nfev=settings.max_evaluations)
    return unpack(sol.x)


def normalized_observations(tracks: Tracks, intrinsics: Intrinsics) -> np.ndarray:
    K = np.array([[intrinsics.fx, 0, intrinsics.cx], [0, intrinsics.fy, intrinsics.cy], [0, 0, 1.0]])
    pts = tracks.obs_xy.reshape(-1, 1, 2).astype(np.float32)
    return cv2.undistortPoints(pts, K, np.array(intrinsics.distortion, float)).reshape(-1, 2)


def refine(recorded: np.ndarray, rings: np.ndarray, tracks: Tracks, intrinsics: Intrinsics,
           settings: RefinementSettings = RefinementSettings(),
           log: Callable[[str], None] = lambda _: None) -> RefinementResult:
    """Refine the recorded poses (frames, 4, 4) of one scan from its feature tracks."""
    problem = Problem(recorded, rings, tracks.obs_frame, tracks.obs_track,
                      normalized_observations(tracks, intrinsics), intrinsics.fx)
    rgb = tracks.obs_rgb
    stages: list[tuple[str, float, float]] = []

    def record(label: str, err: np.ndarray) -> None:
        median, rms = float(np.median(err)), float(np.sqrt(np.mean(err ** 2)))
        stages.append((label, median, rms))
        log(f"{label:34s} median {median:6.2f} px, rms {rms:8.2f} px, {len(err)} observations")

    record("recorded poses", _stats(problem, recorded, triangulate(problem, recorded)))
    ring_params = np.zeros((problem.n_rings, 6))
    ring_params[:, :3] = np.radians(settings.ring_start_deg)
    cams = problem.cameras(ring_params, None)
    points = triangulate(problem, cams)
    record("ring start rotation", _stats(problem, cams, points))

    for round_, threshold in enumerate(settings.outlier_steps_px, start=1):
        ring_params, points = _solve_rings(problem, ring_params, points, settings)
        cams = problem.cameras(ring_params, None)
        err = _stats(problem, cams, points)
        record(f"stage 1, round {round_}", err)
        depth = problem.reprojection(cams, points)[1]
        problem, selected = _keep(problem, (err < threshold) & (depth > settings.min_depth_m))
        rgb = rgb[selected]
        points = triangulate(problem, cams)
    record("stage 1, outliers removed", _stats(problem, cams, points))

    frame_params = np.zeros((problem.n_frames, 6))
    frame_params, points = _solve_frames(problem, ring_params, frame_params, points, settings)
    cams = problem.cameras(ring_params, frame_params)
    err = _stats(problem, cams, points)
    record("stage 2, per-frame corrections", err)
    problem, selected = _keep(problem, err < settings.final_outlier_px)
    rgb = rgb[selected]
    points = triangulate(problem, cams)
    frame_params, points = _solve_frames(problem, ring_params, frame_params, points, settings)
    cams = problem.cameras(ring_params, frame_params)
    err = _stats(problem, cams, points)
    record("stage 2, final", err)

    point_rgb = np.zeros((problem.n_points, 3))
    np.add.at(point_rgb, problem.obs_track, rgb.astype(float))
    point_rgb /= np.bincount(problem.obs_track)[:, None]
    return RefinementResult(cams, points, point_rgb, ring_params, frame_params, err,
                            problem.obs_frame, problem.obs_track, stages)


def refined_frames(frames: Sequence[FrameRecord], cameras: np.ndarray) -> list[FrameRecord]:
    """The input frames with their T_world_cam replaced by the refined poses."""
    return [FrameRecord(id=f.id, image=f.image, stamp=f.stamp, T_world_cam=T, joints=f.joints, mask=f.mask)
            for f, T in zip(frames, cameras)]


def summary_lines(result: RefinementResult) -> list[str]:
    lines = []
    for r, p in enumerate(result.ring_params):
        rot = np.degrees(p[:3])
        lines.append(f"ring {r} correction: rotation {np.round(rot, 2)} deg ({np.linalg.norm(rot):.1f}), "
                     f"shift {np.round(1000 * p[3:], 1)} mm")
    deg = np.degrees(np.linalg.norm(result.frame_params[:, :3], axis=1))
    mm = 1000 * np.linalg.norm(result.frame_params[:, 3:], axis=1)
    lines.append(f"per-frame corrections: rotation median {np.median(deg):.2f} deg (max {deg.max():.2f}), "
                 f"shift median {np.median(mm):.1f} mm (max {mm.max():.1f})")
    return lines
