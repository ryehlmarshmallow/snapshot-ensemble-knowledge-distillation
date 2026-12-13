"""Offline comparison of snapshot-target aggregation rules.

The four aggregation rules proposed for distillation are first evaluated as
pure output-space ensembles on the cached test logits.  This isolates the
effect of the aggregation rule on the teacher's own predictions before any
student is trained.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import load_logits, load_summary, metric_row
from snapshotkd.metrics import softmax


def aggregate(member_logits: np.ndarray, rule: str, weights: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """member_logits: [K, N, C] -> probabilities [N, C]."""
    if rule == "prob":
        return np.mean([softmax(item) for item in member_logits], axis=0)
    if rule == "logit":
        return softmax(member_logits.mean(axis=0))
    if rule == "val_weighted":
        probs = np.stack([softmax(item) for item in member_logits], axis=0)
        normalized = weights / weights.sum()
        return np.tensordot(normalized, probs, axes=(0, 0))
    if rule == "inv_entropy":
        probs = np.stack([softmax(item) for item in member_logits], axis=0)
        entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=-1, keepdims=True)
        sample_weights = np.exp(-entropy / tau)
        sample_weights /= np.clip(sample_weights.sum(axis=0, keepdims=True), 1e-12, None)
        return (probs * sample_weights).sum(axis=0)
    if rule == "logit_std_prob":
        standardized = []
        for item in member_logits:
            mean = item.mean(axis=-1, keepdims=True)
            std = np.clip(item.std(axis=-1, keepdims=True), 1e-6, None)
            standardized.append(softmax((item - mean) / std))
        return np.mean(standardized, axis=0)
    raise ValueError(rule)


def main() -> None:
    run_ids = ["p1_dn40_snap_a02_s300", "p1_wrn_snap_a02_s200", "p1_dn100_snap_a02_s150"]
    output: dict = {}
    for run_id in run_ids:
        path = Path("results/runs") / run_id / "eval" / "test_logits.npz"
        if not path.exists():
            continue
        logits, labels = load_logits(run_id)
        summary = load_summary(run_id)
        keys = sorted(logits)
        weights = np.array([summary["individual"][key]["val_top1"] for key in keys], dtype=np.float64)
        member_logits = np.stack([logits[key] for key in keys], axis=0)
        rows = {}
        for rule in ["prob", "logit", "val_weighted", "inv_entropy", "logit_std_prob"]:
            probs = aggregate(member_logits, rule, weights)
            rows[rule] = metric_row(np.log(np.clip(probs, 1e-12, None)), labels)
        for tau in [0.1, 0.5, 2.0]:
            probs = aggregate(member_logits, "inv_entropy", weights, tau=tau)
            rows[f"inv_entropy_tau{tau}"] = metric_row(np.log(np.clip(probs, 1e-12, None)), labels)
        output[run_id] = {"members": keys, "val_accuracies": weights.tolist(), "rules": rows}
        print(run_id)
        for rule, row in rows.items():
            print(f"  {rule:20s} error={row['error']:.2f} nll={row['nll']:.3f} ece={row['ece']:.2f}")
    path = Path("results/analysis/aggregation_sweep.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, default=float) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
