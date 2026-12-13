"""Collect every finished run into a single CSV/JSON table."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import load_logits, metric_row


def main() -> None:
    rows: list[dict] = []
    for summary_path in sorted(Path("results/runs").glob("*/summary.json")):
        run_id = summary_path.parent.name
        if run_id.startswith("_"):
            continue
        summary = json.loads(summary_path.read_text())
        config = summary.get("config", {})
        individual = summary.get("individual", {})
        last_m = summary.get("last_m") or []
        members = sorted(individual)
        final_key = summary.get("checkpoints", ["final"])[-1] if summary.get("checkpoints") else "final"
        final = individual.get(final_key) or individual.get("final") or (individual[members[-1]] if members else {})
        row = {
            "run_id": run_id,
            "arch": summary.get("arch", config.get("arch")),
            "mode": summary.get("mode", config.get("mode")),
            "regime": summary.get("regime", config.get("regime", "")),
            "params": summary.get("params"),
            "wall_time_s": summary.get("wall_time_s"),
            "peak_vram_mb": summary.get("peak_vram_mb"),
            "epochs": config.get("epochs"),
            "cycles": config.get("cycles"),
            "lr": config.get("lr"),
            "temperature": config.get("temperature"),
            "gamma": config.get("gamma"),
            "aggregation": config.get("aggregation"),
            "n_members": len(members),
            "individual_best_top1": max((item["test_top1"] for item in individual.values()), default=None),
            "ensemble_top1": last_m[-1]["test_top1"] if last_m else final.get("test_top1"),
            "ensemble_error": last_m[-1]["test_error"] if last_m else final.get("test_error"),
            "ensemble_nll": last_m[-1]["test_nll"] if last_m else final.get("test_nll"),
            "ensemble_ece": last_m[-1]["test_ece"] if last_m else final.get("test_ece"),
        }
        if members:
            row["val_top1"] = individual[members[-1]].get("val_top1")
            row["test_nll"] = individual[members[-1]].get("test_nll")
            row["test_ece"] = individual[members[-1]].get("test_ece")
        rows.append(row)

    if not rows:
        print("no completed runs found")
        return
    frame = pd.DataFrame(rows).sort_values(["arch", "mode", "run_id"])
    Path("results").mkdir(exist_ok=True)
    frame.to_csv("results/all_runs.csv", index=False)
    Path("results/all_runs.json").write_text(frame.to_json(orient="records", indent=2) + "\n")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
