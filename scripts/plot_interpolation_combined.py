"""Combined 2x2 interpolation figure: cyclic/no-cycle, raw/BN-recomputed."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from snapshotkd.plotting import COLORS, apply_style, save_figure

RUNS = [
    ("Cyclic snapshot ensemble", "results/analysis/interpolation_p1_dn40_snap_a02_s300.json"),
    ("NoCycle snapshot ensemble", "results/analysis/interpolation_p1_dn40_nocycle_s300.json"),
]


def plot_run(axis, payload: dict, mode: str, title: str) -> None:
    records = payload["results"]
    snapshots = sorted({record["snapshot"] for record in records})
    for index, snapshot in enumerate(snapshots):
        subset = sorted([record for record in records if record["snapshot"] == snapshot], key=lambda item: item["lambda"])
        key = "raw_error" if mode == "raw" else "bn_recomputed_error"
        axis.plot(
            [record["lambda"] for record in subset],
            [record[key] for record in subset],
            "o-",
            color=list(COLORS.values())[index % len(COLORS)],
            label=snapshot,
            markersize=3,
        )
    axis.set_title(title, fontsize=9)
    axis.set_xlabel("$\\lambda$ (0 = snapshot, 1 = final)")
    axis.set_ylabel("Test error (%)")
    axis.set_ylim(0, 100)


def main() -> None:
    apply_style()
    available = [(name, Path(path)) for name, path in RUNS if Path(path).exists()]
    if not available:
        print("no interpolation data")
        return
    fig, axes = plt.subplots(len(available), 2, figsize=(8.2, 2.9 * len(available)), sharex=True, sharey=True)
    if len(available) == 1:
        axes = [axes]
    for row, (name, path) in enumerate(available):
        payload = json.loads(path.read_text())
        plot_run(axes[row][0], payload, "raw", f"{name}: raw interpolation")
        plot_run(axes[row][1], payload, "bn", f"{name}: BatchNorm recomputed")
        axes[row][1].legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    save_figure(fig, "fig5_interpolation_combined")
    print("wrote results/figures/fig5_interpolation_combined.png")


if __name__ == "__main__":
    main()
