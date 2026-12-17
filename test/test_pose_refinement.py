from types import SimpleNamespace

import numpy as np
import pytest

from capture.core.feature_tracks import Tracks, build_tracks
from capture.core.geometry import look_at
from capture.core.model import Intrinsics
from capture.core.pose_refinement import RefinementSettings, pose_matrix, refine, ring_indices


def frames_at(heights):
    return tuple(SimpleNamespace(T_world_cam=np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1.0]]))
                 for z in heights)


def test_pose_matrix_of_zero_is_identity():
    assert np.allclose(pose_matrix(np.zeros(6)), np.eye(4))


def test_pose_matrix_rotation_and_shift():
    T = pose_matrix(np.r_[0, 0, np.pi / 2, 0.1, 0.2, 0.3])
    assert np.allclose(T[:3, :3] @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(T[:3, 3], [0.1, 0.2, 0.3])


def test_build_tracks_links_pairs_into_tracks():
    matches = {(0, 1): ([0, 5], [3, 7]), (1, 2): ([3, 7], [9, 2])}
    assert sorted(build_tracks(matches)) == [[(0, 0), (1, 3), (2, 9)], [(0, 5), (1, 7), (2, 2)]]


def test_build_tracks_drops_tracks_seen_twice_in_one_frame():
    matches = {(0, 1): ([0, 5], [3, 7]), (1, 2): ([3, 7], [9, 2]), (0, 2): ([4], [9]), (2, 3): ([1], [6])}
    # (0, 4) joins the first track, which then holds keypoints 0 and 4 of frame 0
    assert sorted(build_tracks(matches)) == [[(0, 5), (1, 7), (2, 2)], [(2, 1), (3, 6)]]


def test_ring_indices_from_route():
    route = [{"ring": 0, "capture": False}, {"ring": 0, "capture": True}, {"ring": 0, "capture": True},
             {"ring": 1, "capture": True}]
    dataset = SimpleNamespace(metadata={"route": route}, frames=frames_at([0.0, 0.0, 0.0]))
    assert list(ring_indices(dataset)) == [0, 0, 1]


def test_ring_indices_from_heights_without_route():
    dataset = SimpleNamespace(metadata={}, frames=frames_at([-0.30, -0.302, -0.25, -0.251, -0.30]))
    assert list(ring_indices(dataset)) == [0, 0, 1, 1, 0]


def synthetic_scan(ring_error_deg, rng):
    """Two base-sweep rings looking at the origin, points near the origin, and recorded poses
    that are off by one fixed rotation per ring. Only rotations: with a scene this small, a ring
    shift of a few mm is hard to tell apart from a small rotation."""
    intrinsics = Intrinsics(fx=900.0, fy=900.0, cx=320.0, cy=240.0, width=640, height=480)
    true, rings = [], []
    for ring, (radius, height, count) in enumerate(((0.40, 0.30, 10), (0.30, 0.40, 8))):
        for a in np.linspace(0, 2 * np.pi, count, endpoint=False):
            true.append(look_at(np.array([radius * np.cos(a), radius * np.sin(a), height]), np.zeros(3)))
            rings.append(ring)
    true, rings = np.array(true), np.array(rings)
    errors = [pose_matrix(np.r_[np.radians(ring_error_deg[r]), 0.0, 0.0, 0.0]) for r in (0, 1)]
    recorded = np.array([T @ np.linalg.inv(errors[r]) for T, r in zip(true, rings)])

    points = rng.uniform(-0.08, 0.08, (80, 3))
    obs_track, obs_frame, obs_xy = [], [], []
    for f, T in enumerate(true):
        R, C = T[:3, :3], T[:3, 3]
        Xc = (points - C) @ R
        xy = Xc[:, :2] / Xc[:, 2:3] * 900.0 + [320.0, 240.0]
        for t in range(len(points)):
            obs_track.append(t)
            obs_frame.append(f)
            obs_xy.append(xy[t] + rng.normal(0, 0.2, 2))
    tracks = Tracks(np.array(obs_track), np.array(obs_frame), np.array(obs_xy, np.float32),
                    np.zeros((len(obs_track), 3), np.uint8), np.zeros((0, 2), int), np.zeros(0, int))
    return intrinsics, true, recorded, rings, tracks


def test_refine_recovers_the_ring_corrections():
    rng = np.random.default_rng(1)
    intrinsics, true, recorded, rings, tracks = synthetic_scan([(0, 0, 12.0), (1.0, 0, 10.0)], rng)
    settings = RefinementSettings(ring_start_deg=(0.0, 0.0, 10.0), max_evaluations=200)
    result = refine(recorded, rings, tracks, intrinsics, settings)

    assert result.stages[0][1] > 10.0                     # recorded poses are far off
    assert np.median(result.residuals_px) < 0.5           # refined poses fit the noise level
    for T_true, T_est in zip(true, result.cameras):
        angle = np.degrees(np.arccos(np.clip((np.trace(T_true[:3, :3].T @ T_est[:3, :3]) - 1) / 2, -1, 1)))
        # Within a few tenths of a degree: over a 16 cm scene a small rotation and a few mm of
        # ring shift give almost the same image, so the split between them is weakly determined.
        assert angle < 1.0
        assert np.linalg.norm(T_true[:3, 3] - T_est[:3, 3]) < 0.010


def test_refine_rejects_nothing_on_clean_data():
    rng = np.random.default_rng(2)
    intrinsics, _, recorded, rings, tracks = synthetic_scan([(0, 0, 5.0), (0, 0, 5.0)], rng)
    result = refine(recorded, rings, tracks, intrinsics, RefinementSettings(ring_start_deg=(0, 0, 5.0),
                                                                             max_evaluations=100))
    assert result.points.shape == (80, 3)


@pytest.mark.parametrize("bad", ["1,2", "a,b,c"])
def test_parse_triple_rejects_bad_input(bad):
    import argparse
    from capture.tools.refine_poses import parse_triple
    with pytest.raises((argparse.ArgumentTypeError, ValueError)):
        parse_triple(bad)
