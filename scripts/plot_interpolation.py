"""Plot parameter-space interpolation curves (Figure 5 reproduction)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from snapshotkd.plotting import COLORS, apply_style, save_figure


def plot_file(path: Path) -> None:
    payload = json.loads(path.read_text())
    records = payload["results"]
    snapshots = sorted({record["snapshot"] for record in records})
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), sharey=True)
    for index, snapshot in enumerate(snapshots):
        subset = [record for record in records if record["snapshot"] == snapshot]
        subset.sort(key=lambda record: record["lambda"])
        lambdas = [record["lambda"] for record in subset]
        color = list(COLORS.values())[index % len(COLORS)]
        axes[0].plot(lambdas, [record["raw_error"] for record in subset], "o-", color=color, label=snapshot)
        axes[1].plot(lambdas, [record["bn_recomputed_error"] for record in subset], "o-", color=color, label=snapshot)
    for axis, title in zip(axes, ["Raw interpolation", "BatchNorm recomputed"]):
        axis.set_xlabel("$\\lambda$ (0 = snapshot, 1 = final model)")
        axis.set_ylabel("Test error (%)")
        axis.set_title(title)
        axis.legend(fontsize=6)
    fig.suptitle(payload["run_id"])
    fig.tight_layout()
    save_figure(fig, f"fig5_interpolation_{payload['run_id']}")


def main() -> None:
    apply_style()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", default="results/analysis/interpolation_*.json")
    args = parser.parse_args()
    paths = sorted(Path().glob(args.pattern))
    if not paths:
        print("no interpolation files found")
        return
    for path in paths:
        plot_file(path)
        print(f"plotted {path}")


if __name__ == "__main__":
    main()
