"""Conceptual schematic of standard versus cyclic optimisation trajectories.

This is an illustration, not an experimental result: the loss surface and the
trajectories are synthetic.  It is used only to explain the algorithm in the
report and slides, and its caption says so explicitly.

Two details are enforced programmatically:

* the snapshot stars are placed at the numerically located local minima of the
  synthetic surface, so every star sits exactly on the white floor of its basin
  (a white disc is drawn under each star to make that centre visible);
* every label is placed with a small search that scores its distance to the
  trajectories, to the markers, to the other labels and to the frame, and the
  finished figure is checked so that no label touches any of them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import Bbox
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.plotting import COLORS, apply_style, save_figure

# --------------------------------------------------------------------------
# Synthetic landscape: four narrow Gaussian wells on a shallow parabolic bowl.
# --------------------------------------------------------------------------
WELLS = (
    (0.600, 0.900, 1.00),
    (0.750, 0.550, 0.84),
    (0.500, 0.300, 0.74),
    (0.870, 0.200, 0.62),
)
WELL_SIGMA2 = 0.012
X_LIM = (0.12, 1.02)
Y_LIM = (0.02, 1.00)

START = (0.245, 0.930)
SNAPSHOT_COLOR = COLORS["snapshot"]
STANDARD_COLOR = COLORS["single"]
STAR_SIZE = 190
HALO_SIZE = 260
LABEL_BOX = {
    "boxstyle": "round,pad=0.18",
    "facecolor": "white",
    "edgecolor": "none",
    "alpha": 0.92,
}
LABEL_FONT = 9.0
SMALL_FONT = 8.0
CLEARANCE_MIN_PX = 6.0


def surface(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    value = 0.35 * ((x - 0.5) ** 2 + (y - 0.9) ** 2)
    for cx, cy, depth in WELLS:
        value -= depth * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / WELL_SIGMA2)
    return value


def minima() -> np.ndarray:
    """Numerically locate the four local minima of :func:`surface`."""
    found = []
    for cx, cy, _ in WELLS:
        result = minimize(
            lambda p: float(surface(p[0], p[1])),
            (cx, cy),
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 4000},
        )
        if not result.success:
            raise RuntimeError(f"could not locate minimum near {(cx, cy)}")
        found.append(result.x)
    return np.asarray(found, dtype=float)


def bezier(p0, c1, c2, p3, samples: int = 200) -> np.ndarray:
    """Sample a cubic Bezier curve (control points in data coordinates)."""
    p0, c1, c2, p3 = (np.asarray(p, dtype=float) for p in (p0, c1, c2, p3))
    t = np.linspace(0.0, 1.0, samples)[:, None]
    return (
        (1.0 - t) ** 3 * p0
        + 3.0 * (1.0 - t) ** 2 * t * c1
        + 3.0 * (1.0 - t) * t**2 * c2
        + t**3 * p3
    )


def offset_xy(ax, xy, dx_pt: float, dy_pt: float):
    """Data coordinates of the point *dx_pt*, *dy_pt* points away from *xy*."""
    scale = ax.figure.dpi / 72.0
    point = ax.transData.transform(xy) + np.array([dx_pt, dy_pt]) * scale
    return ax.transData.inverted().transform(point)


def _bbox_point_distance(bbox: Bbox, x: float, y: float) -> float:
    dx = max(bbox.x0 - x, 0.0, x - bbox.x1)
    dy = max(bbox.y0 - y, 0.0, y - bbox.y1)
    return float(np.hypot(dx, dy))


def _bbox_polyline_distance(bbox: Bbox, polyline: np.ndarray) -> float:
    dx = np.maximum(np.maximum(bbox.x0 - polyline[:, 0], polyline[:, 0] - bbox.x1), 0.0)
    dy = np.maximum(np.maximum(bbox.y0 - polyline[:, 1], polyline[:, 1] - bbox.y1), 0.0)
    return float(np.hypot(dx, dy).min())


def _clearance(ax, bbox: Bbox, obstacles: dict, pad: float = 2.5):
    """Smallest visual gap (px) between a label box and everything else."""
    box = Bbox.from_extents(bbox.x0 - pad, bbox.y0 - pad, bbox.x1 + pad, bbox.y1 + pad)
    gap = np.inf
    for polyline in obstacles["paths"]:
        gap = min(gap, _bbox_polyline_distance(box, polyline))
    for center, radius in obstacles["markers"]:
        gap = min(gap, _bbox_point_distance(box, *center) - radius)
    for other in obstacles["labels"]:
        if box.overlaps(other):
            gap = min(gap, -1.0)
        else:
            gap = min(gap, _bbox_polyline_distance(box, np.asarray(other.get_points())))

    frame = ax.get_window_extent()
    margin = obstacles["frame_pad"]
    inside = (
        box.x0 >= frame.x0 + margin
        and box.x1 <= frame.x1 - margin
        and box.y0 >= frame.y0 + margin
        and box.y1 <= frame.y1 - margin
    )
    return inside, float(gap)


def place_label(ax, text, anchor, candidates, obstacles, renderer, radius_pt: float):
    """Use the first preferred offset that clears every obstacle."""
    fallback = (-np.inf, None, None)
    for direction in candidates:
        direction = np.asarray(direction, dtype=float)
        direction /= np.hypot(*direction)
        dx, dy = direction * radius_pt
        ha = "left" if dx > 0.3 * radius_pt else "right" if dx < -0.3 * radius_pt else "center"
        va = "bottom" if dy > 0.3 * radius_pt else "top" if dy < -0.3 * radius_pt else "center"
        text.set_position(offset_xy(ax, anchor, dx, dy))
        text.set_ha(ha)
        text.set_va(va)
        bbox = text.get_window_extent(renderer)
        inside, gap = _clearance(ax, bbox, obstacles)
        if gap > fallback[0]:
            fallback = (gap, (dx, dy, ha, va), bbox)
        if inside and gap >= CLEARANCE_MIN_PX:
            return (dx, dy, ha, va), gap
    if fallback[1] is None:
        raise RuntimeError(f"no candidate position for {text.get_text()!r}")
    dx, dy, ha, va = fallback[1]
    text.set_position(offset_xy(ax, anchor, dx, dy))
    text.set_ha(ha)
    text.set_va(va)
    return (dx, dy, ha, va), fallback[0]


def add_arrow(ax, polyline: np.ndarray, fraction: float, color: str, length: float = 0.055) -> None:
    """Draw a direction chevron on top of a sampled trajectory."""
    index = int(round(fraction * (len(polyline) - 1)))
    index = min(max(index, 1), len(polyline) - 2)
    tail_index = index
    while tail_index > 0 and np.linalg.norm(polyline[index] - polyline[tail_index]) < length:
        tail_index -= 1
    ax.add_patch(
        FancyArrowPatch(
            polyline[tail_index],
            polyline[index],
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.5,
            color=color,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=3.5,
        )
    )


def draw_snapshot(ax, xy, color: str) -> None:
    """White basin floor plus the snapshot star that marks the minimum."""
    ax.scatter([xy[0]], [xy[1]], s=HALO_SIZE, color="white", edgecolor="none", zorder=4)
    ax.scatter(
        [xy[0]],
        [xy[1]],
        marker="*",
        s=STAR_SIZE,
        color=color,
        edgecolor="black",
        linewidth=0.4,
        zorder=5,
    )


def measure(ax, text, renderer, obstacles) -> dict:
    bbox = text.get_window_extent(renderer)
    box = Bbox.from_extents(bbox.x0 - 2.5, bbox.y0 - 2.5, bbox.x1 + 2.5, bbox.y1 + 2.5)
    frame = ax.get_window_extent()
    return {
        "path": min(_bbox_polyline_distance(box, path) for path in obstacles["paths"]),
        "marker": min(
            _bbox_point_distance(box, *center) - radius
            for center, radius in obstacles["markers"]
        ),
        "text": min(
            _bbox_polyline_distance(box, np.asarray(other.get_points()))
            for other in obstacles["labels"]
        )
        if obstacles["labels"]
        else np.inf,
        "frame": min(box.x0 - frame.x0, frame.x1 - box.x1, box.y0 - frame.y0, frame.y1 - box.y1),
    }


def main() -> None:
    apply_style()
    plt.rcParams["mathtext.fontset"] = "dejavuserif"

    basins = minima()

    x = np.linspace(X_LIM[0], X_LIM[1], 360)
    y = np.linspace(Y_LIM[0], Y_LIM[1], 360)
    xx, yy = np.meshgrid(x, y)
    zz = surface(xx, yy)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.5), sharex=True, sharey=True)
    for axis in axes:
        axis.contourf(xx, yy, zz, levels=36, cmap="Blues", alpha=0.88)
        axis.contour(xx, yy, zz, levels=14, colors="white", linewidths=0.35, alpha=0.55)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlim(*X_LIM)
        axis.set_ylim(*Y_LIM)
        for spine in axis.spines.values():
            spine.set_color("0.25")
            spine.set_linewidth(0.7)

    # ---------------------------------------------------------------- left
    standard = bezier(START, (0.400, 0.905), (0.520, 0.560), basins[2])
    axes[0].plot(standard[:, 0], standard[:, 1], color=STANDARD_COLOR, linewidth=2.2, zorder=3)
    add_arrow(axes[0], standard, 0.55, STANDARD_COLOR)
    axes[0].scatter(*START, s=30, color="black", zorder=5)
    draw_snapshot(axes[0], basins[2], STANDARD_COLOR)
    axes[0].set_title("Standard schedule: one minimum")

    # --------------------------------------------------------------- right
    cyclic = [
        bezier(START, (0.330, 0.912), (0.462, 0.902), basins[0]),
        bezier(basins[0], (0.800, 0.990), (0.905, 0.760), basins[1]),
        bezier(basins[1], (0.690, 0.640), (0.560, 0.410), basins[2]),
        bezier(basins[2], (0.585, 0.140), (0.762, 0.098), basins[3]),
    ]
    for segment in cyclic:
        axes[1].plot(segment[:, 0], segment[:, 1], color=SNAPSHOT_COLOR, linewidth=2.0, zorder=3)
    add_arrow(axes[1], cyclic[0], 0.55, SNAPSHOT_COLOR)
    add_arrow(axes[1], cyclic[1], 0.80, SNAPSHOT_COLOR)
    add_arrow(axes[1], cyclic[2], 0.45, SNAPSHOT_COLOR)
    add_arrow(axes[1], cyclic[3], 0.45, SNAPSHOT_COLOR)

    axes[1].scatter(*START, s=30, color="black", zorder=5)
    for minimum in basins:
        draw_snapshot(axes[1], minimum, SNAPSHOT_COLOR)
    axes[1].set_title("Cyclic schedule: $M$ minima, $M$ snapshots")

    fig.tight_layout()
    canvas = fig.canvas
    canvas.draw()
    renderer = canvas.get_renderer()
    scale = canvas.figure.dpi / 72.0

    paths = {axes[0]: [axes[0].transData.transform(standard)],
             axes[1]: [axes[1].transData.transform(seg) for seg in cyclic]}
    markers = {axes[0]: [(axes[0].transData.transform(START), 4.0 * scale)],
               axes[1]: [(axes[1].transData.transform(START), 4.0 * scale)]}
    for axis in axes:
        for minimum in basins:
            markers[axis].append(
                (axis.transData.transform(minimum), 10.0 * scale)  # star tip radius
            )
    obstacles = {
        axis: {"paths": paths[axis], "markers": markers[axis], "labels": [], "frame_pad": 5.0}
        for axis in axes
    }

    # -------------------------------------------------------------- labels
    specs = [
        dict(axis=axes[0], text="start", anchor=START, size=SMALL_FONT, radius=11.0,
             candidates=[(-1.0, 0.15), (-1.0, 0.6), (-0.7, 1.0), (0.6, 1.0)]),
        dict(axis=axes[0], text="converged model", anchor=basins[2], size=SMALL_FONT,
             radius=20.0,
             candidates=[(0.0, -1.0), (-0.4, -1.0), (0.4, -1.0), (1.0, -0.3), (-1.0, -0.3)]),
        dict(axis=axes[1], text="start", anchor=START, size=SMALL_FONT, radius=11.0,
             candidates=[(-1.0, 0.15), (-1.0, 0.6), (-0.7, 1.0), (0.6, 1.0)]),
    ]
    theta_directions = [
        [(0.35, -1.0), (0.0, -1.0), (0.9, -0.5), (0.9, 0.7), (-0.7, 1.0)],
        [(0.9, -0.45), (0.0, -1.0), (1.0, 0.1), (0.6, 0.9)],
        [(-1.0, 0.25), (-0.8, -0.7), (0.0, -1.0), (-1.0, -0.1)],
        [(0.35, 1.0), (0.0, 1.0), (1.0, 0.25), (0.8, 0.6)],
    ]
    for index, minimum in enumerate(basins, start=1):
        specs.append(
            dict(
                axis=axes[1],
                text=f"$\\theta_{index}$",
                anchor=minimum,
                size=LABEL_FONT + 0.5,
                radius=16.0,
                candidates=theta_directions[index - 1],
            )
        )

    placed = []
    for spec in specs:
        artist = spec["axis"].text(
            0.0, 0.0, spec["text"], fontsize=spec["size"], zorder=6, bbox=LABEL_BOX
        )
        (dx, dy, ha, va), gap = place_label(
            spec["axis"], artist, spec["anchor"], spec["candidates"],
            obstacles[spec["axis"]], renderer, spec["radius"],
        )
        obstacles[spec["axis"]]["labels"].append(artist.get_window_extent(renderer))
        placed.append((artist, spec, gap))
        print(f"placed {spec['text']:>16s} at ({dx:+5.1f},{dy:+5.1f})pt {ha}/{va} gap={gap:5.1f}px")

    # ------------------------------------------------------- restart callout
    arc = cyclic[1]
    chord = arc[-1] - arc[0]
    normal = np.array([-chord[1], chord[0]])
    normal /= np.linalg.norm(normal)
    signed = (arc - arc[0]) @ normal
    if signed.max() > abs(signed.min()):
        apex = arc[int(np.argmax(signed))]
        outward = normal
    else:
        apex = arc[int(np.argmin(signed))]
        outward = -normal
    callout = axes[1].text(0.0, 0.0, "restart", fontsize=SMALL_FONT, zorder=6, bbox=LABEL_BOX)
    directions = [outward, outward + np.array([0.0, -1.1]), outward + np.array([0.7, -0.2])]
    (cdx, cdy, cha, cva), cgap = place_label(
        axes[1], callout, apex, directions, obstacles[axes[1]], renderer, 30.0
    )
    obstacles[axes[1]]["labels"].append(callout.get_window_extent(renderer))
    placed.append((callout, dict(text="restart", axis=axes[1]), cgap))
    print(f"placed {'restart':>16s} at ({cdx:+5.1f},{cdy:+5.1f})pt {cha}/{cva} gap={cgap:5.1f}px")

    # --------------------------------------------------------------- verify
    canvas.draw()
    renderer = canvas.get_renderer()
    print("\nlabel clearance report (px)")
    print("-" * 74)
    problems = []
    for artist, spec, _ in placed:
        axis = spec["axis"]
        others = [
            other.get_window_extent(renderer)
            for other, _, _ in placed
            if other is not artist
        ]
        local = dict(obstacles[axis])
        local["labels"] = others
        gaps = measure(axis, artist, renderer, local)
        print(
            f"{spec['text']:>16s}  path={gaps['path']:5.1f}  marker={gaps['marker']:5.1f}  "
            f"text={gaps['text']:5.1f}  frame={gaps['frame']:5.1f}"
        )
        if min(gaps.values()) < 2.0:
            problems.append(spec["text"])
    print("-" * 74)

    # arrow from the callout box to the ejection arc
    cbox = callout.get_window_extent(renderer)
    apex_px = axes[1].transData.transform(apex)
    edge_px = np.array(
        [min(max(apex_px[0], cbox.x0), cbox.x1), min(max(apex_px[1], cbox.y0), cbox.y1)]
    )
    axes[1].add_patch(
        FancyArrowPatch(
            axes[1].transData.inverted().transform(edge_px),
            apex,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.9,
            color="0.15",
            shrinkA=2.5,
            shrinkB=0.6,
            zorder=5.5,
            connectionstyle="arc3,rad=0.1",
        )
    )

    if problems:
        raise SystemExit(f"label collision(s): {', '.join(problems)}")
    print("all labels clear")

    save_figure(fig, "fig1_concept")
    print("wrote results/figures/fig1_concept.{pdf,png}")


if __name__ == "__main__":
    main()
