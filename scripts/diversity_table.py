"""Diversity summary table (cyclic versus no-cycle snapshots)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import load_logits, metric_row
from snapshotkd.metrics import ensemble_logits, pairwise_correlation


def summarize(run_id: str) -> dict | None:
    path = Path("results/runs") / run_id / "eval" / "test_logits.npz"
    if not path.exists():
        return None
    logits, labels = load_logits(run_id)
    keys = sorted(logits)
    members = [logits[key] for key in keys]
    correlation = pairwise_correlation(members)
    count = len(keys)
    off_diagonal = correlation[~np.eye(count, dtype=bool)]
    last = min(3, count)
    last_block = correlation[-last:, -last:]
    last_offdiag = last_block[~np.eye(last, dtype=bool)]
    # Prediction disagreement from argmax labels.
    predictions = np.stack([member.argmax(axis=1) for member in members], axis=0)
    disagreement = []
    for i in range(count):
        for j in range(i + 1, count):
            disagreement.append(float((predictions[i] != predictions[j]).mean()))
    ensemble = ensemble_logits(members, mode="prob")
    ensemble_error = metric_row(ensemble.astype(np.float32), labels)["error"]
    best_individual = min(metric_row(member.astype(np.float32), labels)["error"] for member in members)
    oracle = float((predictions == labels[None, :]).any(axis=0).mean() * 100.0)
    return {
        "run_id": run_id,
        "members": count,
        "mean_offdiag_correlation": float(off_diagonal.mean()),
        "mean_last3_correlation": float(last_offdiag.mean()),
        "mean_disagreement": float(np.mean(disagreement) * 100.0),
        "oracle_top1": oracle,
        "best_individual_error": best_individual,
        "ensemble_error": ensemble_error,
        "ensemble_gain_pp": best_individual - ensemble_error,
    }


def main() -> None:
    rows = []
    for label, run_id in [
        ("Snapshot (cyclic)", "p1_dn40_snap_a02_s300"),
        ("NoCycle (step decay)", "p1_dn40_nocycle_s300"),
    ]:
        result = summarize(run_id)
        if result:
            rows.append((label, result))
    lines = [
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Ensemble & Mean corr. & Last-3 corr. & Disagreement (\%) & Oracle (\%) & Gain (pp) \\",
        r"\midrule",
    ]
    payload = {}
    for label, result in rows:
        lines.append(
            f"{label} & {result['mean_offdiag_correlation']:.3f} & "
            f"{result['mean_last3_correlation']:.3f} & {result['mean_disagreement']:.2f} & "
            f"{result['oracle_top1']:.2f} & {result['ensemble_gain_pp']:+.2f} \\\\"
        )
        payload[label] = result
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path("report/tables").mkdir(parents=True, exist_ok=True)
    Path("report/tables/diversity.tex").write_text("\n".join(lines) + "\n")
    Path("results/analysis").mkdir(parents=True, exist_ok=True)
    Path("results/analysis/diversity.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote report/tables/diversity.tex")


if __name__ == "__main__":
    main()
