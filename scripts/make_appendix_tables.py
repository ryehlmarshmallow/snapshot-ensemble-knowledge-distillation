"""Generate the appendix tables of the report from logged artifacts.

Like ``scripts/make_tables.py``, nothing here is typed by hand.  Each cell is
read from one of three artifact locations:

``results/all_runs.json``
    Canonical per-run metrics and measured cost (``wall_time_s``,
    ``peak_vram_mb``), produced by ``scripts/collect_results.py``.
``results/runs/<run_id>/config.json``
    The exact configuration recorded by the training script at launch.
``results/runs/<run_id>/summary.json``
    Per-snapshot (per-cycle) metrics and the cumulative / last-*m* curves.
``results/runs/<run_id>/metrics.jsonl``
    Per-epoch training log; used only for the per-epoch time column.

Tables written
--------------
``appx_cost``        measured cost of the main comparison groups
``appx_seed``        the three same-configuration seeds and the noise floor
``appx_snapshot``    per-cycle detail for the flagship snapshot runs
``appx_inventory``   every run in the study, with configuration and cost

The per-epoch timing column deliberately excludes epoch 1, which includes the
``torch.compile`` warm-up (61.3 s versus 22.0 s steady state for DenseNet-40).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "report" / "tables"
RUNS_DIR = ROOT / "results" / "runs"

ALL_RUNS = {row["run_id"]: row for row in json.loads((ROOT / "results" / "all_runs.json").read_text())}
CANONICAL = json.loads((ROOT / "results" / "canonical_metrics.json").read_text())["runs"]

# Values that scripts/verify_consistency.py forbids anywhere in report/tables:
# they are stale numbers from the pre-reconciliation analysis path.  This
# generator asserts it never emits one, because the check is a substring match
# and legitimate cells can collide with it by accident.
STALE = ["31.20", "70.38", "69.52", "74.12", "30.54", "29.35", "14.53", "0.57 "]

PHASE_LABEL = {"p1": "Reproduction", "p2": "Distillation", "p4": "Ablation", "p5": "Modification"}


def config(run_id: str) -> dict:
    return json.loads((RUNS_DIR / run_id / "config.json").read_text())


def summary(run_id: str) -> dict:
    return json.loads((RUNS_DIR / run_id / "summary.json").read_text())


def median_epoch_seconds(run_id: str) -> float:
    """Median epoch time in seconds, excluding the warm-up first epoch."""
    times: list[float] = []
    with (RUNS_DIR / run_id / "metrics.jsonl").open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "epoch_time_s" in record:
                times.append(record["epoch_time_s"])
    if not times:
        raise SystemExit(f"{run_id}: no epoch timing recorded")
    if len(times) <= 3:
        return statistics.median(times)
    return statistics.median(times[1:])


def write_table(name: str, lines: list[str]) -> None:
    body = "\n".join(lines) + "\n"
    for stale in STALE:
        if stale in body:
            raise SystemExit(f"table {name}: emitted stale value {stale!r}; adjust formatting")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / f"{name}.tex").write_text(body)


def arch_label(arch: str) -> str:
    return {
        "densenet40": "DenseNet-40",
        "densenet100": "DenseNet-100",
        "wrn32_4": "WRN-32-4",
        "resnet20": "ResNet-20",
        "mobilenetv2": "MobileNetV2",
    }.get(arch, arch)


def arch_short(arch: str) -> str:
    return {
        "densenet40": "DN-40",
        "densenet100": "DN-100",
        "wrn32_4": "WRN-32-4",
        "resnet20": "RN-20",
        "mobilenetv2": "MBV2",
    }.get(arch, arch)


def mode_label(mode: str) -> str:
    return {
        "single": "single",
        "nocycle": "NoCycle",
        "singlecycle": "SingleCycle",
        "snapshot": "snapshot",
        "swa": "SWA",
        "kd": "KD",
    }.get(mode, mode)


# ---------------------------------------------------------------------------
# A.1  Measured training cost
# ---------------------------------------------------------------------------
COST_BLOCKS: list[tuple[str, list[str]]] = [
    (
        "DenseNet-40 teachers ($B=300$)",
        [
            "p1_dn40_single_s300",
            "p1_dn40_nocycle_s300",
            "p1_dn40_singlecycle_s300",
            "p1_dn40_snap_a01_s300",
            "p1_dn40_snap_a02_s300",
            "p5_dn40_swa",
        ],
    ),
    (
        "Wide-ResNet-32-4 teachers ($B=200$)",
        [
            "p1_wrn_single_s200",
            "p1_wrn_nocycle_s200",
            "p1_wrn_singlecycle_s200",
            "p1_wrn_snap_a01_s200",
            "p1_wrn_snap_a02_s200",
        ],
    ),
    ("DenseNet-100 teacher ($B=150$, batch 32)", ["p1_dn100_snap_a02_s150"]),
    (
        "ResNet-20 students ($B_s=200$)",
        [
            "p2_rn20_scratch",
            "p2_rn20_kd_dn40",
            "p2_rn20_snapkd_dn40",
            "p2_rn20_snapkd_dn40_cached",
        ],
    ),
    (
        "MobileNetV2 students ($B_s=200$)",
        ["p2_mbv2_scratch", "p2_mbv2_kd_dn40", "p2_mbv2_snapkd_dn40"],
    ),
]


def mode_short(run_id: str) -> str:
    """Inventory mode column: schedule name, or the distillation regime."""
    row = ALL_RUNS[run_id]
    regime = (row.get("regime") or "").strip()
    if not regime:
        return mode_label(row["mode"] or "")
    return {"scratch": "scratch", "single_kd": "KD-single", "ensemble_kd": "KD-ens"}.get(regime, regime)


def cost_label(run_id: str) -> str:
    """Human label for the cost table: schedule for teachers, regime for students."""
    row = ALL_RUNS[run_id]
    canonical_run = CANONICAL.get(run_id, {})
    protocol = canonical_run.get("protocol") or {}
    regime = (row.get("regime") or "").strip()
    if not regime:
        label = mode_label(row["mode"] or "")
        if row["mode"] == "snapshot":
            lr = config(run_id).get("lr")
            if lr is not None:
                label = f"snapshot $\\alpha_0={lr:.1f}$"
        return label
    cached = "cached" if protocol.get("cached_targets") else "on-the-fly"
    members = len(protocol.get("teacher_run_ids") or [])
    if regime == "scratch":
        return "scratch (hard labels)"
    if regime == "single_kd":
        return f"single KD ({cached})"
    if regime == "ensemble_kd":
        teacher_ids = protocol.get("teacher_run_ids") or []
        teacher_run = CANONICAL.get(teacher_ids[0], {}) if len(teacher_ids) == 1 else {}
        teacher_name = {
            "densenet40": "DN-40",
            "densenet100": "DN-100",
            "wrn32_4": "WRN-32-4",
        }.get(teacher_run.get("arch", ""), "")
        if teacher_name:
            n_snapshots = len(teacher_run.get("checkpoints") or []) or members
            return f"snapshot KD ({teacher_name}, {n_snapshots}-snap, {cached})"
        return f"snapshot KD, {members} teacher{'s' if members != 1 else ''} ({cached})"
    return regime


def cost_table() -> None:
    lines = [
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Configuration & Run id & $B$ & $M$ & s/epoch & Wall (min) & Peak VRAM (GB) \\",
        r"\midrule",
    ]
    for block_index, (block, run_ids) in enumerate(COST_BLOCKS):
        if block_index:
            lines.append(r"\midrule")
        lines.append(
            r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % block
        )
        for run_id in run_ids:
            row = ALL_RUNS[run_id]
            cfg = config(run_id)
            lines.append(
                f"{cost_label(run_id)} & \\texttt{{{run_id.replace('_', chr(92) + '_')}}} & "
                f"{row['epochs']} & {int(row['cycles']) if row['cycles'] else 1} & "
                f"{median_epoch_seconds(run_id):.1f} & "
                f"{row['wall_time_s'] / 60:.1f} & "
                f"{row['peak_vram_mb'] / 1024:.2f} \\\\"
            )
    total_wall = sum(row["wall_time_s"] for row in ALL_RUNS.values())
    lines += [
        r"\midrule",
        r"\multicolumn{5}{@{}l}{All 64 runs in the study} & "
        f"{total_wall / 60:.0f} & \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    write_table("appx_cost", lines)


# ---------------------------------------------------------------------------
# A.2  Seed variance
# ---------------------------------------------------------------------------
SEED_RUNS = [
    (0, "p1_dn40_single_s300"),
    (1, "p1_dn40_true_s300_seed1"),
    (2, "p1_dn40_true_s300_seed2"),
]


def seed_table() -> None:
    errors: list[float] = []
    lines = [
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Seed & Run id & Test error (\%) & Top-1 (\%) & NLL & ECE (\%) \\",
        r"\midrule",
    ]
    for seed, run_id in SEED_RUNS:
        run = ALL_RUNS[run_id]
        error = run["ensemble_error"]
        errors.append(error)
        lines.append(
            f"{seed} & \\texttt{{{run_id.replace('_', chr(92) + '_')}}} & "
            f"{error:.2f} & {100.0 - float(f'{error:.2f}'):.2f} & "
            f"{run['test_nll']:.3f} & {run['test_ece']:.2f} \\\\"
        )
    sd = statistics.stdev(errors)
    span = r"\multicolumn{2}{@{}l}{%s}"
    lines += [
        r"\midrule",
        (span % "Mean") + f" & {statistics.mean(errors):.2f} & & & \\\\",
        (span % "Standard deviation") + f" & {sd:.2f} & & & \\\\",
        (span % r"Range (max $-$ min)") + f" & {max(errors) - min(errors):.2f} & & & \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    write_table("appx_seed", lines)


# ---------------------------------------------------------------------------
# A.3  Per-cycle detail
# ---------------------------------------------------------------------------
SNAPSHOT_RUNS = ["p1_dn40_snap_a02_s300", "p1_wrn_snap_a02_s200"]


def snapshot_table() -> None:
    lines = [
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\toprule",
        r"Run & Member & Epoch & Val top-1 (\%) & Test error (\%) & NLL & ECE (\%) \\",
        r"\midrule",
    ]
    for index, run_id in enumerate(SNAPSHOT_RUNS):
        if index:
            lines.append(r"\midrule")
        data = CANONICAL[run_id]
        lines.append(
            r"\multicolumn{7}{@{}l}{\emph{%s}} \\" % run_id.replace("_", r"\_")
        )
        for name, member in data["individual"].items():
            lines.append(
                f" & \\texttt{{{name.replace('_', chr(92) + '_')}}} & {member['epoch']} & "
                f"{member['val_top1']:.2f} & {member['test_error']:.2f} & "
                f"{member['test_nll']:.3f} & {member['test_ece']:.2f} \\\\"
            )
        final = data["final"]
        lines.append(
            f" & \\emph{{all {final['m']} members}} & -- & -- & "
            f"{final['test_error']:.2f} & {final['test_nll']:.3f} & "
            f"{final['test_ece']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("appx_snapshot", lines)


# ---------------------------------------------------------------------------
# A.4  Full run inventory
# ---------------------------------------------------------------------------
def inventory_table() -> None:
    run_ids = sorted(run_id for run_id in ALL_RUNS if not run_id.startswith("_smoke"))
    lines = [
        r"{\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}lcrrrrrrrrr@{}}",
        r"\caption{Complete run inventory. Every run referenced anywhere in the "
        r"report appears here with the configuration recorded in its "
        r"\texttt{config.json} and the cost measured by the training loop. "
        r"$B$ is the training budget in epochs, $M$ the number of cycles, "
        r"\emph{bs} the batch size, \emph{tf} the training fraction (1.00 means "
        r"full use of the run's training partition: the default 45k split, "
        r"except \texttt{p1\_dn40\_single\_49k\_s300}, whose config has "
        r"\texttt{val\_fraction=0.02} and \texttt{train\_fraction=1.0}, so "
        r"1.00 there means its full 49k partition), and \emph{s/ep} the median "
        r"seconds per epoch excluding the warm-up first epoch.}"
        r"\label{tab:appx-inventory}\\",
        r"\toprule",
        r"Run id & Arch & Mode & $B$ & $M$ & bs & tf & Seed & Err (\%) & Wall (min) & s/ep \\",
        r"\midrule",
        r"\endfirsthead",
        r"\multicolumn{11}{@{}l}{\emph{Table \ref{tab:appx-inventory}, continued}} \\",
        r"\toprule",
        r"Run id & Arch & Mode & $B$ & $M$ & bs & tf & Seed & Err (\%) & Wall (min) & s/ep \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]
    for run_id in run_ids:
        row = ALL_RUNS[run_id]
        cfg = config(run_id)
        lines.append(
            f"\\texttt{{{run_id.replace('_', chr(92) + '_')}}} & {arch_short(row['arch'])} & "
            f"{mode_short(run_id)} & {row['epochs']} & "
            f"{int(row['cycles']) if row['cycles'] else 1} & "
            f"{cfg.get('batch_size', '--')} & {cfg.get('train_fraction', 1.0):.2f} & "
            f"{cfg.get('seed', 0)} & {row['ensemble_error']:.2f} & "
            f"{row['wall_time_s'] / 60:.1f} & {median_epoch_seconds(run_id):.1f} \\\\"
        )
    lines += [r"\end{longtable}", r"}"]
    write_table("appx_inventory", lines)


# ---------------------------------------------------------------------------
# A.5  Logged artifacts
# ---------------------------------------------------------------------------
ARTIFACTS = [
    ("config.json", r"resolved hyperparameters"),
    ("metrics.jsonl", r"per-epoch loss, accuracy, LR, time"),
    ("summary.json", r"run metrics, wall time, peak VRAM"),
    ("eval/metrics.json", r"metrics from the float16 cache"),
    ("eval/metrics_fp32.json", r"metrics from float32 logits"),
    ("eval/metrics_canonical.json", r"canonical member metrics"),
    ("eval/test_logits.npz", r"test logits per checkpoint"),
    ("eval/val_logits.npz", r"validation logits per checkpoint"),
    ("eval/test_logits_fp32.npz", r"float32 test logits"),
]

TOP_LEVEL = [
    ("all_runs.json", r"per-run metrics and measured cost"),
    ("canonical_metrics.json", r"single source of truth"),
    ("efficiency.json", r"latency, MACs, inference memory"),
    ("report_numbers.json", r"headline numbers for the presentation"),
]


def artifacts_table() -> None:
    run_ids = [run_id for run_id in ALL_RUNS if not run_id.startswith("_smoke")]
    lines = [
        r"\begin{tabular}{@{}llr@{}}",
        r"\toprule",
        r"Artifact & Content & Runs \\",
        r"\midrule",
        r"\multicolumn{3}{@{}l}{\emph{Per run: \texttt{results/runs/<run\_id>/}}} \\",
    ]
    for name, content in ARTIFACTS:
        present = sum(1 for run_id in run_ids if (RUNS_DIR / run_id / name).exists())
        escaped = name.replace("_", chr(92) + "_")
        lines.append(f"\\texttt{{{escaped}}} & {content} & {present} \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{3}{@{}l}{\emph{Study level: \texttt{results/}}} \\")
    for name, content in TOP_LEVEL:
        escaped = name.replace("_", chr(92) + "_")
        lines.append(f"\\texttt{{{escaped}}} & {content} & -- \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
    ]
    write_table("appx_artifacts", lines)


# ---------------------------------------------------------------------------
# A.6  Hyperparameter selection provenance
# ---------------------------------------------------------------------------
TEMPERATURES = [
    (1, "p4_kd_wrn_rn20_T1"),
    (2, "p4_kd_wrn_rn20_T2"),
    (4, "p2_rn20_kd_wrn"),
    (8, "p4_kd_wrn_rn20_T8"),
    (16, "p4_kd_wrn_rn20_T16"),
]
GAMMAS = [
    (0.1, "p4_kd_wrn_rn20_g01"),
    (0.3, "p4_kd_wrn_rn20_g03"),
    (0.5, "p4_kd_wrn_rn20_g05"),
    (0.7, "p4_kd_wrn_rn20_g07"),
    (0.9, "p2_rn20_kd_wrn"),
]


def selection_table() -> None:
    def final(run_id: str) -> dict:
        return CANONICAL[run_id]["individual"]["final"]

    best_t = max(TEMPERATURES, key=lambda item: final(item[1])["val_top1"])
    best_g = max(GAMMAS, key=lambda item: final(item[1])["val_top1"])
    lines = [
        r"\begin{tabular}{@{}lrrrl@{}}",
        r"\toprule",
        r"Parameter & Value & Val top-1 (\%) & Test error (\%) & Selected \\",
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Temperature sweep ($\gamma=0.9$, single-teacher Wide-ResNet-32-4)}} \\",
    ]
    for value, run_id in TEMPERATURES:
        row = final(run_id)
        mark = r"\emph{val-optimal}" if value == best_t[0] else ""
        lines.append(
            f"$T$ & ${value}$ & {row['val_top1']:.2f} & {row['test_error']:.2f} & {mark} \\\\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\emph{Loss-weight sweep ($T=4$, single-teacher Wide-ResNet-32-4)}} \\",
    ]
    for value, run_id in GAMMAS:
        row = final(run_id)
        mark = r"\emph{val-optimal}" if value == best_g[0] else ""
        lines.append(
            f"$\\gamma$ & ${value:.1f}$ & {row['val_top1']:.2f} & {row['test_error']:.2f} & {mark} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("appx_selection", lines)


def main() -> None:
    cost_table()
    seed_table()
    snapshot_table()
    inventory_table()
    artifacts_table()
    selection_table()
    print("appendix tables written to report/tables/")


if __name__ == "__main__":
    main()
