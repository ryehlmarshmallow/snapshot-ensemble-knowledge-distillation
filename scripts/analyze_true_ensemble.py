"""Compare the snapshot ensemble with an ensemble of independently trained models.

Reproduces the right panel of Figure 4 in Huang et al. (2017) with the
independently trained DenseNet-40 members available in this workspace.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import ensemble_curve, load_logits
from snapshotkd.metrics import ensemble_logits
from snapshotkd.plotting import COLORS, apply_style, save_figure

RUNS = ["p1_dn40_single_s300", "p1_dn40_true_s300_seed1", "p1_dn40_true_s300_seed2"]


def main() -> None:
    apply_style()
    available: list[tuple[str, np.ndarray]] = []
    labels = None
    for run_id in RUNS:
        path = Path("results/runs") / run_id / "eval" / "test_logits.npz"
        if not path.exists():
            continue
        logits, run_labels = load_logits(run_id)
        key = sorted(logits)[-1]
        available.append((run_id, logits[key]))
        labels = run_labels
    if labels is None or len(available) < 2:
        print("not enough true-ensemble members yet")
        return

    curve = []
    for size in range(1, len(available) + 1):
        averaged = ensemble_logits([logits for _, logits in available[:size]], mode="prob")
        from snapshotkd.metrics import error_rate

        curve.append({"m": size, "error": error_rate(averaged.astype(np.float32), labels)})

    snapshot_curve = None
    snapshot_path = Path("results/runs/p1_dn40_snap_a02_s300/summary.json")
    if snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text())
        snapshot_curve = snapshot["last_m"]

    fig, axis = plt.subplots(figsize=(4.2, 3.0))
    axis.plot([row["m"] for row in curve], [row["error"] for row in curve], "o-",
              color=COLORS["true"], label="True ensemble")
    if snapshot_curve is not None:
        axis.plot([row["m"] for row in snapshot_curve[: len(curve)]],
                  [row["test_error"] for row in snapshot_curve[: len(curve)]], "s--",
                  color=COLORS["snapshot"], label="Snapshot ensemble")
    axis.set_xlabel("Number of models")
    axis.set_xticks(range(1, len(curve) + 1))
    axis.set_ylabel("Test error (%)")
    axis.legend()
    fig.tight_layout()
    save_figure(fig, "fig4_true_vs_snapshot")

    Path("results/analysis").mkdir(parents=True, exist_ok=True)
    (Path("results/analysis") / "true_ensemble.json").write_text(
        json.dumps({"members": [run for run, _ in available], "curve": curve}, indent=2) + "\n"
    )
    print(json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
