"""Calibrate the camera intrinsics from a checkerboard scan (25 mm squares, board taped under the arm).

Run a normal scan with the board in view, then:

    python -m capture.tools.calibrate checkerboard_scan_dir
    python -m capture.tools.calibrate checkerboard_scan_dir --into scan_1 scan_2 scan_3

Writes intrinsics_calibrated.json (same format as intrinsics.json) into the checkerboard scan, and copies it
into every scan given with --into, where refine_poses and check_board read it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ..core import schema
from ..core.calibration import calibrate, detect_grid, rounded, usable_views
from ..core.dataset_reader import load_dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan_dir", type=Path, help="scan of the checkerboard")
    parser.add_argument("--into", type=Path, nargs="*", default=[], help="scan folders to copy the result into")
    parser.add_argument("--max-view-error", type=float, default=1.5,
                        help="drop the worst view until every view is within this rms [px]")
    args = parser.parse_args(argv)

    dataset = load_dataset(args.scan_dir)
    views, size = [], None
    for frame in dataset.frames:
        gray = cv2.imread(str(dataset.image_path(frame)), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(dataset.image_path(frame))
        size = (gray.shape[1], gray.shape[0])
        view = detect_grid(gray, frame.id)
        if view is not None:
            views.append(view)
    usable = usable_views(views)
    print(f"{args.scan_dir.name}: grid found in {len(views)} of {len(dataset.frames)} frames, {len(usable)} usable")

    result = calibrate(usable, size, args.max_view_error)
    for frame_id, error in result.dropped:
        print(f"  dropped frame {frame_id:2d} (view error {error:.2f} px)")
    k = result.intrinsics
    sfx, sfy, scx, scy = result.std_fx_fy_cx_cy
    print(f"{len(result.used)} views, rms {result.rms_px:.3f} px, worst view {max(result.view_errors.values()):.2f} px")
    print(f"  fx {k.fx:.2f} ± {sfx:.1f}, fy {k.fy:.2f} ± {sfy:.1f}, cx {k.cx:.2f} ± {scx:.1f}, cy {k.cy:.2f} ± {scy:.1f}")
    print(f"  k1 {k.distortion[0]:.4f}, k2 {k.distortion[1]:.4f}")

    data = rounded(k).to_dict()
    for scan_dir in [args.scan_dir, *args.into]:
        out = scan_dir / schema.CALIBRATED_INTRINSICS_FILE
        schema.write_json(out, data)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
