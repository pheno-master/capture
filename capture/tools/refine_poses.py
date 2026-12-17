"""Refine the recorded camera poses of a scan from its own images.

Finds SIFT feature tracks over all view pairs, then runs the two-stage bundle
adjustment of capture.core.pose_refinement, starting from the recorded robot
poses. Needs the calibrated intrinsics in the scan folder (see the calibrate
command). Writes poses_refined.json next to poses.json, in the same format.

    python -m capture.tools.refine_poses scan_dir
    python -m capture.tools.refine_poses scan_dir --ring-start-deg 0,0,0 --debug-dir /tmp/ba
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..core import schema
from ..core.dataset_reader import load_dataset
from ..core.feature_tracks import TrackSettings, Tracks, compute_tracks
from ..core.model import Intrinsics
from ..core.pose_refinement import RefinementSettings, refine, refined_frames, ring_indices, summary_lines


def parse_triple(text: str) -> tuple[float, float, float]:
    values = tuple(float(v) for v in text.split(","))
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated numbers, e.g. -10,5,-43")
    return values  # type: ignore[return-value]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan_dir", type=Path)
    parser.add_argument("--intrinsics", type=Path, default=None,
                        help=f"calibrated intrinsics (default: scan_dir/{schema.CALIBRATED_INTRINSICS_FILE})")
    parser.add_argument("--ring-start-deg", type=parse_triple, default=RefinementSettings().ring_start_deg,
                        help="starting rotation of every ring correction, as a rotation vector in degrees")
    parser.add_argument("--tracks", type=Path, default=None, help="reuse feature tracks saved with --debug-dir")
    parser.add_argument("--debug-dir", type=Path, default=None,
                        help="also write tracks.npz and bundle.npz (points, corrections, residuals) here")
    args = parser.parse_args(argv)

    dataset = load_dataset(args.scan_dir)
    intrinsics_path = args.intrinsics or args.scan_dir / schema.CALIBRATED_INTRINSICS_FILE
    if not intrinsics_path.exists():
        parser.error(f"{intrinsics_path} not found: run the calibrate command first, or pass --intrinsics")
    intrinsics = Intrinsics.from_dict(schema.read_json(intrinsics_path))

    start = time.time()
    if args.tracks:
        tracks = Tracks.load(args.tracks)
    else:
        tracks = compute_tracks(dataset, TrackSettings())
    print(f"{args.scan_dir.name}: {len(tracks.pairs)} matched pairs, {tracks.track_count} tracks, "
          f"{time.time() - start:.0f} s")

    recorded = np.array([np.asarray(f.T_world_cam, float) for f in dataset.frames])
    rings = ring_indices(dataset)
    settings = RefinementSettings(ring_start_deg=args.ring_start_deg)
    result = refine(recorded, rings, tracks, intrinsics, settings, log=lambda line: print(f"  {line}"))
    for line in summary_lines(result):
        print(f"  {line}")

    frames = refined_frames(dataset.frames, result.cameras)
    out = args.scan_dir / schema.REFINED_POSES_FILE
    schema.write_json(out, {"schema_version": schema.SCHEMA_VERSION, "convention": schema.CONVENTION,
                            "frames": [f.to_dict() for f in frames]})
    print(f"wrote {out} ({time.time() - start:.0f} s in total)")

    if args.debug_dir:
        args.debug_dir.mkdir(parents=True, exist_ok=True)
        tracks.save(args.debug_dir / "tracks.npz")
        np.savez(args.debug_dir / "bundle.npz", cams=result.cameras, points=result.points, rgb=result.point_rgb,
                 ring_params=result.ring_params, frame_params=result.frame_params, err=result.residuals_px,
                 obs_frame=result.obs_frame, obs_track=result.obs_track)


if __name__ == "__main__":
    main()
