"""Accuracy versus inference cost: parameters and multiply-accumulates."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

ROOT = Path("results")
FIG = ROOT / "figures"
RUNS = ROOT / "runs"
COLORS = {
    "teacher": "#3B5BA5",
    "snapshot": "#C44E52",
    "true": "#7B4FA0",
    "student": "#55A868",
    "kd": "#2E7D4F",
    "swa": "#C9A227",
}


from snapshotkd.analysis import canonical_final


def final_error(run_id: str) -> float | None:
    row = canonical_final(run_id)
    return None if row is None else float(row["test_error"])


def ensemble_error(run_id: str) -> float | None:
    return final_error(run_id)


def true_ensemble_error() -> float | None:
    path = Path("results/analysis/true_ensemble.json")
    if not path.exists():
        return None
    curve = json.loads(path.read_text())["curve"]
    return float(curve[-1]["error"]) if curve else None


def main() -> None:
    efficiency = json.loads((ROOT / "efficiency.json").read_text())
    models = {row["arch"]: row for row in efficiency["models"]}
    points = []

    def add(label, arch, passes, error, family, dx=0.0, dy=0.0):
        if error is None:
            return
        model = models[arch]
        points.append(
            {
                "label": label,
                "params": model["params"] / 1e6,
                "macs": model["macs_forward"] * passes / 1e9,
                "error": error,
                "family": family,
                "dx": dx,
                "dy": dy,
            }
        )

    add("DenseNet-40 single", "densenet40", 1, final_error("p1_dn40_single_s300"), "teacher")
    add("DenseNet-40 snapshot", "densenet40", 6, ensemble_error("p1_dn40_snap_a02_s300"), "snapshot")
    add("WRN-32-4 single", "wrn32_4", 1, final_error("p1_wrn_single_s200"), "teacher")
    add("WRN-32-4 snapshot", "wrn32_4", 5, ensemble_error("p1_wrn_snap_a02_s200"), "snapshot")
    add("DenseNet-100 single", "densenet100", 1, final_error("p1_dn100_snap_a02_s150"), "teacher")
    add("DenseNet-100 snapshot", "densenet100", 5, ensemble_error("p1_dn100_snap_a02_s150"), "snapshot")
    add("True ensemble (3 seeds)", "densenet40", 3, true_ensemble_error(), "true")
    add("ResNet-20 scratch", "resnet20", 1, final_error("p2_rn20_scratch"), "student")
    add("ResNet-20 single KD", "resnet20", 1, final_error("p2_rn20_kd_dn40"), "kd")
    add("ResNet-20 snapshot KD", "resnet20", 1, final_error("p2_rn20_snapkd_dn40"), "kd")
    add("ResNet-20 DKD", "resnet20", 1, final_error("p5_rn20_dkd_2575"), "kd")
    add("MobileNetV2 scratch", "mobilenetv2", 1, final_error("p2_mbv2_scratch"), "student")
    add("MobileNetV2 single KD", "mobilenetv2", 1, final_error("p2_mbv2_kd_dn40"), "kd")
    add("MobileNetV2 snapshot KD", "mobilenetv2", 1, final_error("p2_mbv2_snapkd_dn40"), "kd")
    add("SWA DenseNet-40", "densenet40", 1, final_error("p5_dn40_swa"), "swa")
    add("SWA-trained KD student", "resnet20", 1, final_error("p5_rn20_swa_kd"), "swa")

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 9,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    for axis, key, xlabel in [
        (axes[0], "params", "Parameters (millions, log scale)"),
        (axes[1], "macs", "Inference MACs (G, log scale)"),
    ]:
        for family, color in COLORS.items():
            subset = [point for point in points if point["family"] == family]
            if not subset:
                continue
            axis.scatter(
                [point[key] for point in subset],
                [point["error"] for point in subset],
                s=46,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                label={"teacher": "teacher single", "snapshot": "snapshot ensemble", "true": "true ensemble", "student": "student scratch", "kd": "student KD", "swa": "SWA"}[family],
                zorder=3,
            )
        axis.set_xscale("log")
        ticks = [0.3, 0.5, 1, 2, 3, 5, 10, 20, 30] if key == "params" else [0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20]
        axis.xaxis.set_major_locator(FixedLocator([tick for tick in ticks if 0.8 * min(point[key] for point in points) <= tick <= 1.2 * max(point[key] for point in points)]))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_ylim(17.5, 35.0)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Test error (%)")
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)

    axes[0].legend(fontsize=7.5, loc="upper right", frameon=False)
    figure.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIG / "fig_efficiency_pareto.png", dpi=220)
    figure.savefig(FIG / "fig_efficiency_pareto.pdf")
    plt.close(figure)
    print("wrote results/figures/fig_efficiency_pareto.{png,pdf}")


if __name__ == "__main__":
    main()
