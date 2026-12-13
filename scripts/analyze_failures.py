"""Failure-case audit: superclass confusions, per-class errors, capacity gap.

Produces the evidence for the report's "why it works and where it fails"
section: decomposing errors into intra- versus inter-superclass confusions,
comparing per-class error changes under ensembling and distillation, and
relating teacher soft-target entropy to the student's gain.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import (
    load_logits,
    load_summary,
    per_class_error,
    superclass_breakdown,
    top_confusions,
)
from snapshotkd.metrics import ensemble_logits, softmax
from snapshotkd.plotting import COLORS, apply_style, save_figure

OUT = Path("results/analysis")


def aggregate_logits(run_id: str) -> tuple[np.ndarray, np.ndarray]:
    logits, labels = load_logits(run_id)
    keys = sorted(logits)
    if len(keys) == 1:
        return logits[keys[0]], labels
    return ensemble_logits([logits[key] for key in keys], mode="prob"), labels


def teacher_entropy(run_id: str) -> dict | None:
    if not (Path("results/runs") / run_id / "eval" / "test_logits.npz").exists():
        return None
    logits, labels = load_logits(run_id)
    keys = sorted(logits)
    probs = np.mean([softmax(logits[key]) for key in keys], axis=0)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1)
    row = superclass_breakdown(np.log(np.clip(probs, 1e-12, None)), labels)
    return {
        "run_id": run_id,
        "members": len(keys),
        "mean_entropy": float(entropy.mean()),
        "median_entropy": float(np.median(entropy)),
        "ensemble_error": row["error_rate"],
        "intra_share": row["intra_share"],
    }


def main() -> None:
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"teachers": {}, "students": {}, "audits": {}, "top_confusions": {}}

    for run_id in ["p1_dn40_single_s300", "p1_dn40_snap_a02_s300", "p1_wrn_single_s200",
                   "p1_wrn_snap_a02_s200", "p1_dn100_snap_a02_s150"]:
        entropy = teacher_entropy(run_id)
        if entropy is not None:
            report["teachers"][run_id] = entropy

    for run_id in ["p2_rn20_scratch", "p2_rn20_snapkd_dn40", "p2_rn20_snapkd_wrn",
                   "p2_rn20_snapkd_dn100", "p2_mbv2_scratch", "p2_mbv2_snapkd_dn40"]:
        if (Path("results/runs") / run_id / "summary.json").exists():
            summary = load_summary(run_id)
            report["students"][run_id] = {
                "test_error": summary["individual"]["final"]["test_error"],
                "test_nll": summary["individual"]["final"]["test_nll"],
                "test_ece": summary["individual"]["final"]["test_ece"],
            }

    comparisons = [
        ("p1_dn40_single_s300", "p1_dn40_snap_a02_s300"),
        ("p2_rn20_scratch", "p2_rn20_snapkd_dn40"),
        ("p2_mbv2_scratch", "p2_mbv2_snapkd_dn40"),
    ]
    for base_id, improved_id in comparisons:
        if not ((Path("results/runs") / base_id).exists() and (Path("results/runs") / improved_id).exists()):
            continue
        base_logits, labels = aggregate_logits(base_id)
        improved_logits, _ = aggregate_logits(improved_id)
        base_classes = {row["class"]: row["error_rate"] for row in per_class_error(base_logits, labels)}
        improved_classes = {row["class"]: row["error_rate"] for row in per_class_error(improved_logits, labels)}
        deltas = {cls: base_classes[cls] - improved_classes[cls] for cls in base_classes}
        report["audits"][f"{base_id}__vs__{improved_id}"] = {
            "base_superclass": superclass_breakdown(base_logits, labels),
            "improved_superclass": superclass_breakdown(improved_logits, labels),
            "mean_per_class_gain_pp": float(np.mean(list(deltas.values()))),
            "classes_improved": int(sum(delta > 0 for delta in deltas.values())),
            "classes_worsened": int(sum(delta < 0 for delta in deltas.values())),
        }
        report["top_confusions"][improved_id] = top_confusions(improved_logits, labels, top_k=15)

        ordered = sorted(deltas.items(), key=lambda item: -item[1])
        fig, axis = plt.subplots(figsize=(7.0, 2.8))
        axis.bar([item[0] for item in ordered], [item[1] for item in ordered],
                 color=[COLORS["ensemble_kd"] if delta >= 0 else COLORS["snapshot"] for _, delta in ordered])
        axis.set_xlabel("Fine class index")
        axis.set_ylabel("Error reduction (pp)")
        axis.set_title(f"{improved_id} relative to {base_id}")
        fig.tight_layout()
        save_figure(fig, f"fig_perclass_delta_{base_id}__{improved_id}")

    if (Path("results/runs") / "p1_dn40_snap_a02_s300" / "summary.json").exists():
        logits, labels = aggregate_logits("p1_dn40_snap_a02_s300")
        mapping = json.loads(Path("results/metadata/cifar100_fine_to_coarse.json").read_text())
        coarse = np.array([mapping[str(index)] for index in range(100)])
        names = json.loads(Path("results/metadata/cifar100_class_names.json").read_text())["coarse"]
        matrix = np.zeros((20, 20), dtype=np.int64)
        predictions = logits.argmax(axis=1)
        for true, predicted in zip(coarse[labels], coarse[predictions]):
            matrix[true, predicted] += 1
        row_sums = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, np.clip(row_sums, 1, None), out=np.zeros_like(matrix, dtype=float))
        fig, axis = plt.subplots(figsize=(6.6, 5.4))
        image = axis.imshow(normalized, cmap="magma", vmin=0.0, vmax=1.0)
        short = [name.replace("_", " ")[:16] for name in names]
        axis.set_xticks(range(20)); axis.set_yticks(range(20))
        axis.set_xticklabels(short, rotation=90, fontsize=6)
        axis.set_yticklabels(short, fontsize=6)
        axis.set_xlabel("Predicted superclass"); axis.set_ylabel("True superclass")
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Row-normalized rate")
        fig.tight_layout()
        save_figure(fig, "fig_superclass_confusion")
        report["superclass_confusion_dn40_snap"] = normalized.tolist()

    if report["teachers"]:
        fig, axis = plt.subplots(figsize=(4.6, 3.0))
        names = list(report["teachers"])
        entropies = [report["teachers"][name]["mean_entropy"] for name in names]
        axis.bar(range(len(names)), entropies, color=COLORS["single"])
        axis.set_xticks(range(len(names)))
        axis.set_xticklabels([name.replace("p1_", "").replace("_s300", "").replace("_s200", "").replace("_s150", "")
                              for name in names], rotation=20, ha="right", fontsize=7)
        axis.set_ylabel("Mean ensemble soft-target entropy")
        fig.tight_layout()
        save_figure(fig, "fig_teacher_entropy")

    (OUT / "failure_audit.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    print(f"wrote {OUT / 'failure_audit.json'}")


if __name__ == "__main__":
    main()
