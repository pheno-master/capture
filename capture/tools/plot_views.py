"""Plot camera views: the views planned by a scan config, or the poses of a captured scan.

Draws (a) the camera positions with short ticks along the viewing direction
and (b) a top view with the capture order, colored by ring. Lengths are in mm.
Writes <out>.pdf and <out>.png.

    python -m capture.tools.plot_views --config config/scan_apw.yaml --out view_plan
    python -m capture.tools.plot_views --scan scan_dir --poses refined --out view_plan_scan1
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..core import schema

COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#8a5cc7")
MARKERS = ("o", "s", "^", "D")
INK, MUTED, GRID = "#2b2b2a", "#6b6a64", "#d9d8d2"
TICK_MM = 35.0


@dataclass(frozen=True)
class Ring:
    positions: np.ndarray    # (n, 3) camera centres [mm], relative to the plant centre
    directions: np.ndarray   # (n, 3) unit viewing directions


def views_from_config(config_path: Path) -> tuple[list[Ring], np.ndarray]:
    """Planned views of a config, relative to its plant centre, in capture order."""
    from ..core.config import load_config
    from ..core.views import hemisphere_views, ring_poses

    spec = load_config(config_path).views
    centre = np.array(spec.center)
    rings = []
    radii = spec.ring_radii() if hasattr(spec, "ring_radii") else (None,) * len(spec.elevations_deg)
    for elevation, count, radius in zip(spec.elevations_deg, spec.ring_sizes(), radii):
        poses = ring_poses(spec, elevation, count, radius)
        rings.append(Ring(np.array([(T[:3, 3] - centre) * 1000 for T in poses]),
                          np.array([T[:3, 2] for T in poses])))
    order = np.array([(T[:3, 3] - centre) * 1000 for T in hemisphere_views(spec)])
    return rings, order


def views_from_scan(scan_dir: Path, poses: str) -> tuple[list[Ring], np.ndarray]:
    """Captured views of a scan, relative to the planned plant centre, in capture order."""
    from ..core.dataset_reader import load_dataset
    from ..core.model import FrameRecord
    from ..core.pose_refinement import ring_indices

    dataset = load_dataset(scan_dir)
    frames = dataset.frames
    if poses == "refined":
        frames = tuple(FrameRecord.from_dict(f)
                       for f in schema.read_json(scan_dir / schema.REFINED_POSES_FILE)["frames"])
    views = dataset.metadata.get("config", {}).get("views", {}) if isinstance(dataset.metadata, dict) else {}
    centre = np.array(views.get("center", (0.0, 0.0, 0.0)), float)
    T = np.array([np.asarray(f.T_world_cam, float) for f in frames])
    positions, directions = (T[:, :3, 3] - centre) * 1000, T[:, :3, 2]
    ring_of = ring_indices(dataset)
    rings = [Ring(positions[ring_of == r], directions[ring_of == r]) for r in range(int(ring_of.max()) + 1)]
    return rings, positions


def elevation_deg(ring: Ring) -> float:
    p = ring.positions
    return float(np.median(np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))))


def plot(rings: Sequence[Ring], order: np.ndarray, out: Path, title_a: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(6.3, 2.9))

    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot(*order.T, color=GRID, lw=1.0, zorder=1)
    for i, ring in enumerate(rings):
        color = COLORS[i % len(COLORS)]
        ax.scatter(*ring.positions.T, color=color, marker=MARKERS[i % len(MARKERS)], s=22, depthshade=False,
                   edgecolors="white", linewidths=0.6)
        for p, d in zip(ring.positions, ring.directions):
            ax.plot(*np.stack([p, p + TICK_MM * d]).T, color=color, lw=1.0)
    ax.scatter([0], [0], [0], color=INK, marker="*", s=60)
    ax.set_xlabel("x [mm]", labelpad=-6)
    ax.set_ylabel("y [mm]", labelpad=-6)
    ax.set_zlabel("z [mm]", labelpad=-8)
    ax.tick_params(pad=-3, labelsize=7)
    ax.view_init(elev=22, azim=-60)
    ax.set_box_aspect((1, 1, 0.75))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor(GRID)
    ax.set_title(f"(a) {title_a}", fontsize=9, color=INK)

    bx = fig.add_subplot(1, 2, 2)
    bx.plot(*order[:, :2].T, color=GRID, lw=1.0, zorder=1)
    for i, ring in enumerate(rings):
        bx.scatter(*ring.positions[:, :2].T, color=COLORS[i % len(COLORS)], marker=MARKERS[i % len(MARKERS)],
                   s=26, edgecolors="white", linewidths=0.6, zorder=3,
                   label=f"{elevation_deg(ring):.0f}° ({len(ring.positions)} views)")
    start, end = order[0, :2], order[-1, :2]
    bx.annotate("start", start, xytext=(start[0] + 30, start[1] - 40), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    bx.annotate("end", end, xytext=(end[0] + 30, end[1] + 30), fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    bx.scatter([0], [0], color=INK, marker="*", s=60, zorder=4, label="plant centre")
    bx.set_aspect("equal")
    bx.set_xlabel("x [mm]")
    bx.set_ylabel("y [mm]")
    bx.grid(color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    bx.set_title("(b) Top view and capture order", fontsize=9, color=INK)

    handles, labels = bx.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8,
               title="Ring elevation", title_fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.2, wspace=0.25)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=130)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="plot the views planned by this scan config")
    source.add_argument("--scan", type=Path, help="plot the poses of this scan folder")
    parser.add_argument("--poses", choices=("recorded", "refined"), default="recorded",
                        help="which poses of --scan to plot")
    parser.add_argument("--out", type=Path, default=Path("view_plan"), help="output path without extension")
    args = parser.parse_args(argv)

    if args.config:
        rings, order = views_from_config(args.config)
        title = "Planned camera positions"
    else:
        rings, order = views_from_scan(args.scan, args.poses)
        title = f"Camera positions ({args.poses} poses)"
    plot(rings, order, args.out, title)
    print(f"{len(order)} views, wrote {args.out.with_suffix('.pdf')} and {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
