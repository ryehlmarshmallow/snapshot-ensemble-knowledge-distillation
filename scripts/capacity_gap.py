"""Teacher-capacity analysis for distillation.

Compares three teachers at a fixed student and KD configuration: teacher test
error, mean soft-target entropy, student test error, gain over the scratch
student, and the student-teacher KL divergence on the test set.  This is the
evidence for the capacity-gap discussion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import canonical_run, load_logits, metric_row
from snapshotkd.metrics import ensemble_logits, softmax
from snapshotkd.plotting import COLORS, apply_style, save_figure

PAIRS = [
    ("DenseNet-40", "p1_dn40_snap_a02_s300", "p2_rn20_snapkd_dn40", "p2_rn20_kd_dn40"),
    ("Wide-ResNet-32-4", "p1_wrn_snap_a02_s200", "p2_rn20_snapkd_wrn", "p2_rn20_kd_wrn"),
    ("DenseNet-100", "p1_dn100_snap_a02_s150", "p2_rn20_snapkd_dn100", "p2_rn20_kd_dn100"),
]


def teacher_members(run_id: str) -> tuple[np.ndarray, np.ndarray]:
    logits, labels = load_logits(run_id)
    keys = sorted(logits)
    return np.stack([logits[key] for key in keys], axis=0), labels


def aggregate_probs(member_logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return np.mean([softmax(item, temperature=temperature) for item in member_logits], axis=0)


def student_probs(run_id: str) -> np.ndarray:
    logits, _ = load_logits(run_id)
    return logits[sorted(logits)[-1]]


def main() -> None:
    apply_style()
    scratch_path = Path("results/runs/p2_rn20_scratch/summary.json")
    scratch_error = None
    if scratch_path.exists():
        scratch_error = json.loads(scratch_path.read_text())["individual"]["final"]["test_error"]

    rows = []
    for name, teacher_id, student_id, single_id in PAIRS:
        if not (Path("results/runs") / teacher_id / "summary.json").exists():
            continue
        if not (Path("results/runs") / student_id / "summary.json").exists():
            continue
        members, labels = teacher_members(teacher_id)
        probs = aggregate_probs(members, temperature=1.0)
        teacher_metrics = metric_row(np.log(np.clip(probs, 1e-12, None)), labels)
        entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1).mean()
        student_logits = student_probs(student_id)
        student_metrics = metric_row(student_logits, labels)
        student_run = canonical_run(student_id)
        student_cached = bool(student_run and student_run["protocol"].get("cached_targets"))
        student_probs_t = softmax(student_logits, temperature=4.0)
        teacher_probs_t = np.clip(aggregate_probs(members, temperature=4.0), 1e-12, None)
        teacher_probs_t = teacher_probs_t / teacher_probs_t.sum(axis=1, keepdims=True)
        kl = float((teacher_probs_t * (np.log(teacher_probs_t) - np.log(np.clip(student_probs_t, 1e-12, None)))).sum(axis=1).mean())
        rows.append(
            {
                "teacher": name,
                "teacher_id": teacher_id,
                "student_id": student_id,
                "single_teacher_student_id": single_id,
                "teacher_error": teacher_metrics["error"],
                "teacher_nll": teacher_metrics["nll"],
                "teacher_entropy": float(entropy),
                "student_error": student_metrics["error"],
                "student_nll": student_metrics["nll"],
                "student_cached_targets": student_cached,
                "student_gain_vs_scratch": (scratch_error - student_metrics["error"]) if scratch_error is not None else None,
                "student_teacher_kl_T4": kl,
            }
        )

    if rows:
        fig, axis = plt.subplots(figsize=(6.6, 4.2))
        sizes = {"DenseNet-40": 1.10, "Wide-ResNet-32-4": 7.42, "DenseNet-100": 28.28}
        offsets = {"DenseNet-40": (14, -18), "Wide-ResNet-32-4": (-12, -30), "DenseNet-100": (12, 16)}
        align = {"DenseNet-40": "left", "Wide-ResNet-32-4": "right", "DenseNet-100": "left"}
        for row in rows:
            cached = bool(row.get("student_cached_targets"))
            axis.scatter(row["teacher_error"], row["student_error"], s=70, color=COLORS["kd"],
                         edgecolor="white", linewidth=0.6, zorder=3,
                         marker="o" if not cached else "s", alpha=1.0 if not cached else 0.55)
            axis.annotate(
                f"{row['teacher']} ({sizes.get(row['teacher'], 0):.1f}M)\n{row['student_error']:.2f}%"
                + (" (cached)" if cached else " (on-the-fly)"),
                (row["teacher_error"], row["student_error"]),
                xytext=offsets.get(row["teacher"], (8, 8)), textcoords="offset points", fontsize=8,
                ha=align.get(row["teacher"], "left"),
            )

        # Like-for-like cached control for the DenseNet-40 teacher: the same
        # ensemble teacher, the same student, but static clean-image targets.
        # Plotting it next to the on-the-fly point makes the protocol confound
        # in the raw 1.52 pp gap visible rather than implicit.
        cached_control = metric_row(student_probs("p2_rn20_snapkd_dn40_cached"), labels)
        axis.scatter([rows[0]["teacher_error"]], [cached_control["error"]], s=70, marker="s",
                     facecolor="white", edgecolor=COLORS["kd"], linewidth=1.2, zorder=4)
        axis.annotate(
            f"DenseNet-40 cached control\n{cached_control['error']:.2f}%",
            (rows[0]["teacher_error"], cached_control["error"]),
            xytext=(14, 2), textcoords="offset points", fontsize=8, ha="left",
        )

        from matplotlib.lines import Line2D
        axis.legend(
            handles=[
                Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["kd"], markersize=7,
                       label="on-the-fly targets"),
                Line2D([0], [0], marker="s", color="w", markerfacecolor=COLORS["kd"], alpha=0.55,
                       markeredgecolor="white", markersize=7, label="cached clean-image targets"),
                Line2D([0], [0], marker="s", color="w", markerfacecolor="white",
                       markeredgecolor=COLORS["kd"], markeredgewidth=1.2, markersize=7,
                       label="DenseNet-40 cached control"),
            ],
            fontsize=7, loc="upper right", frameon=False,
        )
        axis.set_xlabel("Teacher test error (%)", fontsize=11)
        axis.set_ylabel("ResNet-20 snapshot-KD error (%)", fontsize=11)
        axis.set_title("More accurate teacher, worse student", fontsize=12)
        axis.tick_params(labelsize=9)
        axis.set_xlim(17.5, 27.5)
        axis.set_ylim(28.5, 32.4)
        axis.grid(alpha=0.25)
        axis.set_axisbelow(True)
        fig.tight_layout()
        save_figure(fig, "fig_capacity_gap")
        rows.append({"teacher": "DenseNet-40 (cached control)", "teacher_error": rows[0]["teacher_error"],
                     "student_error": cached_control["error"], "student_cached_targets": True})

    output = Path("results/analysis/capacity_gap.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"scratch_error": scratch_error, "rows": rows}, indent=2) + "\n")
    print(json.dumps(rows, indent=2))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
