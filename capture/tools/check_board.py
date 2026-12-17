"""Check camera poses against the taped-down checkerboard: its plane must agree between all frames.

Run it once with the recorded and once with the refined poses to compare them.
All scans given are summarized together, since the board did not move between them.

    python -m capture.tools.check_board scan_1 scan_2 scan_3 --poses refined
    python -m capture.tools.check_board scan_1 scan_2 scan_3 --poses recorded
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..core import schema
from ..core.board_check import observe_board, summarize
from ..core.dataset_reader import load_dataset
from ..core.model import FrameRecord, Intrinsics

SQUARE_M = 0.025


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan_dirs", type=Path, nargs="+")
    parser.add_argument("--poses", choices=("recorded", "refined"), default="refined")
    parser.add_argument("--square", type=float, default=SQUARE_M, help="checkerboard square size [m]")
    args = parser.parse_args(argv)

    observations = []
    for scan_dir in args.scan_dirs:
        dataset = load_dataset(scan_dir)
        intrinsics_path = scan_dir / schema.CALIBRATED_INTRINSICS_FILE
        if not intrinsics_path.exists():
            parser.error(f"{intrinsics_path} not found: run the calibrate command first")
        intrinsics = Intrinsics.from_dict(schema.read_json(intrinsics_path))
        frames = dataset.frames
        if args.poses == "refined":
            poses = schema.read_json(scan_dir / schema.REFINED_POSES_FILE)
            frames = tuple(FrameRecord.from_dict(f) for f in poses["frames"])
        found = observe_board(dataset, frames, intrinsics, args.square, scan_dir.name)
        observations += found
        print(f"{scan_dir.name}: board found in {len(found)} frames")

    s = summarize(observations)
    print(f"{args.poses} poses, {s.frames} frames:")
    print(f"  plane tilt from the mean: median {s.tilt_median_deg:.2f} deg, max {s.tilt_max_deg:.2f} deg")
    print(f"  plane height: range {s.height_range_mm:.1f} mm, std {s.height_std_mm:.1f} mm, "
          f"median {s.height_median_m:.4f} m")
    print(f"  mean board normal from vertical: {s.normal_from_vertical_deg:.1f} deg")


if __name__ == "__main__":
    main()
