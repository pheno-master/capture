"""Feature tracks for one scan: SIFT in every frame, matches over all view pairs, linked into tracks.

A track is one physical point seen in several frames. The pose refinement
triangulates each track and adjusts the camera poses until the reprojections
agree with the detected keypoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .dataset_reader import Dataset


@dataclass(frozen=True)
class TrackSettings:
    sift_features: int = 5000
    ratio: float = 0.75          # Lowe's ratio test
    ransac_px: float = 2.0       # fundamental-matrix inlier threshold
    min_inliers: int = 15        # a view pair with fewer verified matches is dropped


@dataclass(frozen=True)
class Tracks:
    """All observations of all tracks, one row per (track, frame) pair."""

    obs_track: np.ndarray    # (n,) track index
    obs_frame: np.ndarray    # (n,) frame index into dataset.frames
    obs_xy: np.ndarray       # (n, 2) pixel position, distorted image
    obs_rgb: np.ndarray      # (n, 3) uint8 color at the keypoint
    pairs: np.ndarray        # (m, 2) view pairs with verified matches
    pair_counts: np.ndarray  # (m,) verified matches per pair

    @property
    def track_count(self) -> int:
        return int(self.obs_track.max()) + 1 if len(self.obs_track) else 0

    def save(self, path: Path) -> None:
        np.savez(path, obs_track=self.obs_track, obs_frame=self.obs_frame, obs_xy=self.obs_xy,
                 obs_rgb=self.obs_rgb, pairs=self.pairs, pair_counts=self.pair_counts)

    @classmethod
    def load(cls, path: Path) -> "Tracks":
        d = np.load(path)
        return cls(d["obs_track"], d["obs_frame"], d["obs_xy"], d["obs_rgb"], d["pairs"], d["pair_counts"])


@dataclass(frozen=True)
class Features:
    keypoints: np.ndarray    # (k, 2) float32
    descriptors: np.ndarray  # (k, 128) float32
    colors: np.ndarray       # (k, 3) uint8, RGB


def detect_features(image_bgr: np.ndarray, sift: cv2.SIFT) -> Features:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    kp, desc = sift.detectAndCompute(gray, None)
    points = np.float32([k.pt for k in kp]).reshape(-1, 2)
    height, width = image_bgr.shape[:2]
    xy = np.clip(points.round().astype(int), 0, [width - 1, height - 1])
    colors = image_bgr[xy[:, 1], xy[:, 0], ::-1]
    if desc is None:
        desc = np.zeros((0, 128), np.float32)
    return Features(points, desc, colors)


def match_pair(a: Features, b: Features, matcher: cv2.DescriptorMatcher,
               settings: TrackSettings) -> tuple[np.ndarray, np.ndarray] | None:
    """Ratio-test matches between two frames, verified by a RANSAC fundamental matrix.
    Returns the keypoint indices in a and b, or None if too few survive."""
    if len(a.descriptors) < 2 or len(b.descriptors) < 2:
        return None
    knn = matcher.knnMatch(a.descriptors, b.descriptors, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < settings.ratio * n.distance]
    if len(good) < settings.min_inliers:
        return None
    ia = np.array([m.queryIdx for m in good])
    ib = np.array([m.trainIdx for m in good])
    _, inliers = cv2.findFundamentalMat(a.keypoints[ia], b.keypoints[ib], cv2.FM_RANSAC, settings.ransac_px, 0.999)
    if inliers is None or inliers.sum() < settings.min_inliers:
        return None
    keep = inliers.ravel().astype(bool)
    return ia[keep], ib[keep]


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_tracks(matches: dict[tuple[int, int], tuple[Sequence[int], Sequence[int]]]) -> list[list[tuple[int, int]]]:
    """Link pairwise matches into tracks of (frame, keypoint) nodes.
    A track that contains two keypoints of the same frame is inconsistent and dropped."""
    uf = UnionFind()
    for (a, b), (ia, ib) in matches.items():
        for i, j in zip(ia, ib):
            uf.union((a, int(i)), (b, int(j)))
    groups: dict = {}
    for node in list(uf.parent):
        groups.setdefault(uf.find(node), []).append(node)
    tracks = []
    for members in groups.values():
        frames = [f for f, _ in members]
        if len(members) < 2 or len(set(frames)) != len(frames):
            continue
        tracks.append(sorted(members))
    return tracks


def compute_tracks(dataset: Dataset, settings: TrackSettings = TrackSettings()) -> Tracks:
    sift = cv2.SIFT_create(settings.sift_features)
    features = []
    for frame in dataset.frames:
        image = cv2.imread(str(dataset.image_path(frame)))
        if image is None:
            raise FileNotFoundError(dataset.image_path(frame))
        features.append(detect_features(image, sift))

    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
    matches = {}
    for a in range(len(features)):
        for b in range(a + 1, len(features)):
            m = match_pair(features[a], features[b], matcher, settings)
            if m is not None:
                matches[(a, b)] = m

    obs_track, obs_frame, obs_xy, obs_rgb = [], [], [], []
    for t, members in enumerate(build_tracks(matches)):
        for f, k in members:
            obs_track.append(t)
            obs_frame.append(f)
            obs_xy.append(features[f].keypoints[k])
            obs_rgb.append(features[f].colors[k])
    return Tracks(
        obs_track=np.array(obs_track, int),
        obs_frame=np.array(obs_frame, int),
        obs_xy=np.array(obs_xy, np.float32).reshape(-1, 2),
        obs_rgb=np.array(obs_rgb, np.uint8).reshape(-1, 3),
        pairs=np.array(list(matches.keys()), int).reshape(-1, 2),
        pair_counts=np.array([len(v[0]) for v in matches.values()], int),
    )
