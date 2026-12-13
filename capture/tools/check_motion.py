"""Show, for a finished scan, how much each image changed from the previous one
and how far the arm was sent in between: the same numbers the scan uses to
notice that the real arm did not move. Useful to check the threshold
(CaptureSettings.min_image_change) on a real scan.

    ros2 run capture check_motion /home/jetson/scans/scan_...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ..core.capture import CaptureSettings
from ..core.dataset_reader import load_dataset
from ..core.motion_check import image_change, joint_move


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scan_dir", type=Path)
    args = p.parse_args(argv)

    settings = CaptureSettings()
    data = load_dataset(args.scan_dir)
    print(f"{'frame':>5}  {'image change':>12}  {'arm sent (rad)':>14}")
    previous = None
    for frame in data.frames:
        image = cv2.imread(str(data.image_path(frame)))
        if image is None:
            print(f"{frame.id:5d}  (image missing)")
            continue
        if previous is not None:
            change = image_change(previous[0], image)
            sent = joint_move(previous[1], frame.joints)
            flag = ("  <-- the arm did not move" if sent >= settings.min_move_rad
                    and change < settings.min_image_change else "")
            print(f"{frame.id:5d}  {change:12.1f}  {sent:14.2f}{flag}")
        previous = (image, frame.joints)
    print(f"\nthe scan stops when the image changes less than {settings.min_image_change} although the arm "
          f"was sent at least {settings.min_move_rad} rad further")


if __name__ == "__main__":
    main()
