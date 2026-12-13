"""Phase 1 diagnostics: loss dynamics, ensemble scaling, diversity, calibration.

Produces the JSON tables and publication figures for the DenseNet-40 / WRN
reproduction.  All inputs are cached run artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import (
    calibration_bins,
    diversity_stats,
    ensemble_curve,
    load_logits,
    load_summary,
    metric_row,
    superclass_breakdown,
)
from snapshotkd.metrics import ensemble_logits, softmax
from snapshotkd.plotting import COLORS, apply_style, save_figure


def read_metrics(run_id: str) -> list[dict]:
    path = Path("results/runs") / run_id / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_loss_dynamics(run_ids: list[str], name: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for run_id in run_ids:
        rows = read_metrics(run_id)
        if not rows:
            continue
        epochs = [row["epoch"] for row in rows]
        mode = load_summary(run_id)["mode"]
        color = COLORS.get("snapshot" if mode == "snapshot" else "single", COLORS["grey"])
        label = {
            "p1_dn40_single_s300": "Single model (step decay)",
            "p1_dn40_snap_a02_s300": "Snapshot (cyclic, $\\alpha_0=0.2$)",
            "p1_dn40_snap_a01_s300": "Snapshot (cyclic, $\\alpha_0=0.1$)",
            "p1_dn40_nocycle_s300": "NoCycle (step decay)",
            "p1_wrn_single_s200": "WRN single model (step decay)",
            "p1_wrn_snap_a02_s200": "WRN snapshot (cyclic, $\\alpha_0=0.2$)",
        }.get(run_id, run_id)
        axes[0].plot(epochs, [row["train_loss"] for row in rows], color=color, label=label)
        val_rows = [row for row in rows if "val_top1" in row and row["val_top1"] is not None]
        axes[1].plot([row["epoch"] for row in val_rows], [row["val_top1"] for row in val_rows],
                     color=color, label=label)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss")
    axes[0].set_yscale("log")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation top-1 accuracy (%)")
    for axis in axes:
        axis.legend()
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, name)


def plot_cycle_dynamics(run_id: str, name: str) -> None:
    rows = read_metrics(run_id)
    if not rows:
        return
    epochs = [row["epoch"] for row in rows]
    boundaries = [row["epoch"] for row in rows if row["epoch"] % 50 == 0]
    fig, axis = plt.subplots(figsize=(6.4, 3.0))
    axis.plot(epochs, [row["train_loss"] for row in rows], color=COLORS["snapshot"], label="Training loss")
    axis.set_yscale("log")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Training loss (log scale)")
    for boundary in boundaries:
        axis.axvline(boundary, color=COLORS["grey"], linestyle="--", linewidth=0.8, alpha=0.7)
    for boundary in boundaries:
        subset = [row for row in rows if row["epoch"] == boundary and "val_top1" in row]
        for row in subset:
            axis.scatter([row["epoch"]], [row["train_loss"]], marker="*", s=110, color=COLORS["single"],
                         edgecolor="black", linewidth=0.4, zorder=5)
    axis.legend()
    fig.tight_layout()
    save_figure(fig, name)


def plot_ensemble_size(run_id: str, name: str) -> dict:
    logits, labels = load_logits(run_id)
    summary = load_summary(run_id)
    keys = sorted(logits)
    individual = [metric_row(logits[key], labels)["error"] for key in keys]
    cumulative = ensemble_curve(logits, labels, "cumulative")
    last = ensemble_curve(logits, labels, "last")

    fig, axis = plt.subplots(figsize=(4.4, 3.2))
    axis.plot(range(1, len(keys) + 1), individual, "o--", color=COLORS["grey"], label="Individual snapshot")
    axis.plot([row["m"] for row in cumulative], [row["error"] for row in cumulative], "s-", color=COLORS["single"], label="Cumulative $1..m$")
    axis.plot([row["m"] for row in last], [row["error"] for row in last], "^-", color=COLORS["snapshot"], label="Last $m$")
    axis.set_xlabel("Ensemble size $m$")
    axis.set_ylabel("Test error (%)")
    axis.set_xticks(range(1, len(keys) + 1))
    axis.legend()
    axis.set_title(summary.get("model_label", run_id))
    fig.tight_layout()
    save_figure(fig, name)
    return {"individual": individual, "cumulative": cumulative, "last": last}


def correlation_heatmap(logits: dict[str, np.ndarray], labels: np.ndarray, name: str, title: str) -> dict:
    stats = diversity_stats(logits, labels)
    matrix = np.array(stats["correlation"])
    fig, axis = plt.subplots(figsize=(3.8, 3.2))
    image = axis.imshow(matrix, vmin=0.5, vmax=1.0, cmap="viridis")
    count = matrix.shape[0]
    axis.set_xticks(range(count))
    axis.set_yticks(range(count))
    axis.set_xticklabels(range(1, count + 1))
    axis.set_yticklabels(range(1, count + 1))
    axis.set_xlabel("Snapshot index")
    axis.set_ylabel("Snapshot index")
    for i in range(count):
        for j in range(count):
            axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6,
                      color="white" if matrix[i, j] < 0.8 else "black")
    axis.set_title(title)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Pearson $r$")
    fig.tight_layout()
    save_figure(fig, name)
    return stats


def calibration_plot(run_ids: list[str], name: str) -> None:
    fig, axis = plt.subplots(figsize=(4.2, 3.4))
    axis.plot([0, 100], [0, 100], "--", color=COLORS["grey"], linewidth=1, label="Perfect calibration")
    for index, run_id in enumerate(run_ids):
        logits, labels = load_logits(run_id)
        keys = sorted(logits)
        if len(keys) > 1:
            averaged = ensemble_logits([logits[key] for key in keys], mode="prob")
            bins = [b for b in calibration_bins(averaged, labels) if b["count"] >= 20]
            label = "Snapshot ensemble (m=6)" if "snap" in run_id else f"{run_id} (ensemble)"
        else:
            bins = [b for b in calibration_bins(logits[keys[-1]], labels) if b["count"] >= 20]
            label = "Single model (step decay)" if "single" in run_id else f"{run_id} (single)"
        color = list(COLORS.values())[index % len(COLORS)]
        axis.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", color=color, label=label, markersize=3)
    axis.set_xlabel("Mean confidence (%)")
    axis.set_ylabel("Empirical accuracy (%)")
    axis.legend(fontsize=6)
    fig.tight_layout()
    save_figure(fig, name)


def superclass_plot(run_ids: list[str], name: str) -> None:
    labels_out: list[str] = []
    intra: list[float] = []
    inter: list[float] = []
    for run_id in run_ids:
        logits, labels = load_logits(run_id)
        keys = sorted(logits)
        if len(keys) > 1:
            averaged = ensemble_logits([logits[key] for key in keys], mode="prob")
            breakdown = superclass_breakdown(averaged, labels)
        else:
            breakdown = superclass_breakdown(logits[keys[-1]], labels)
        labels_out.append({
            "p1_dn40_single_s300": "Single model",
            "p1_dn40_snap_a02_s300": "Snapshot ensemble",
            "p1_dn40_nocycle_s300": "NoCycle ensemble",
        }.get(run_id, run_id))
        intra.append(breakdown["intra_superclass"] / breakdown["n"] * 100.0)
        inter.append(breakdown["inter_superclass"] / breakdown["n"] * 100.0)

    fig, axis = plt.subplots(figsize=(6.0, 3.2))
    x = np.arange(len(labels_out))
    axis.bar(x, intra, color=COLORS["single"], label="Intra-superclass")
    axis.bar(x, inter, bottom=intra, color=COLORS["snapshot"], label="Inter-superclass")
    axis.set_xticks(x)
    axis.set_xticklabels([label.replace("p1_", "") for label in labels_out], rotation=0, ha="center", fontsize=8)
    axis.set_ylabel("Test error (%)")
    axis.set_ylim(0, 30.5)
    # Legend is placed above the axes so it cannot cover the NoCycle bar.
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    save_figure(fig, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/analysis/phase1_diagnostics.json")
    args = parser.parse_args()
    apply_style()

    summary: dict = {}
    if all((Path("results/runs") / run).exists() for run in ["p1_dn40_single_s300", "p1_dn40_snap_a02_s300"]):
        plot_loss_dynamics(
            ["p1_dn40_single_s300", "p1_dn40_snap_a02_s300"],
            "fig2_loss_dynamics_dn40",
            "DenseNet-40 on CIFAR-100: standard vs cyclic schedule",
        )
        if (Path("results/runs") / "p1_dn40_snap_a02_s300").exists():
            plot_cycle_dynamics("p1_dn40_snap_a02_s300", "fig_snapshot_cycles")
        for run_id in ["p1_dn40_snap_a02_s300", "p1_dn40_snap_a01_s300"]:
            if (Path("results/runs") / run_id / "eval" / "test_logits.npz").exists():
                summary[run_id] = plot_ensemble_size(run_id, f"fig3_ensemble_size_{run_id.split('_')[-2]}")
        for run_id in ["p1_dn40_snap_a02_s300", "p1_dn40_nocycle_s300"]:
            if (Path("results/runs") / run_id / "eval" / "test_logits.npz").exists():
                logits, labels = load_logits(run_id)
                summary[f"{run_id}_diversity"] = correlation_heatmap(
                    logits, labels, f"fig6_correlation_{run_id.split('_')[-2]}",
                    "Snapshot ensemble (cyclic, $\\alpha_0=0.2$)" if "a02" in run_id else "NoCycle snapshot ensemble"
                )
        calibration_plot(
            [run for run in ["p1_dn40_single_s300", "p1_dn40_snap_a02_s300"]
             if (Path("results/runs") / run / "eval" / "test_logits.npz").exists()],
            "fig_calibration_dn40",
        )
        superclass_plot(
            [run for run in ["p1_dn40_single_s300", "p1_dn40_snap_a02_s300", "p1_dn40_nocycle_s300"]
             if (Path("results/runs") / run / "eval" / "test_logits.npz").exists()],
            "fig_superclass_dn40",
        )

    if (Path("results/runs") / "p1_wrn_single_s200" / "eval" / "test_logits.npz").exists():
        plot_loss_dynamics(
            ["p1_wrn_single_s200", "p1_wrn_snap_a02_s200"],
            "fig2_loss_dynamics_wrn",
            "Wide-ResNet-32-4 on CIFAR-100: standard vs cyclic schedule",
        )
        plot_ensemble_size("p1_wrn_snap_a02_s200", "fig3_ensemble_size_wrn_a02")
        for run_id in ["p1_wrn_snap_a02_s200", "p1_wrn_nocycle_s200"]:
            if (Path("results/runs") / run_id / "eval" / "test_logits.npz").exists():
                logits, labels = load_logits(run_id)
                correlation_heatmap(
                    logits, labels, f"fig6_correlation_wrn_{'cyclic' if 'snap' in run_id else 'nocycle'}",
                    "WRN snapshot ensemble (cyclic)" if "snap" in run_id else "WRN NoCycle ensemble",
                )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
