"""Generate every LaTeX table in the report from the canonical metric table.

The single source of truth is ``results/canonical_metrics.json`` (produced by
``scripts/reconcile_metrics.py`` from the cached test logits).  No number is
read from prose, a notebook, or a hand-maintained summary: each cell is loaded
from that file, which in turn is rebuilt from
``results/runs/<run_id>/eval/test_logits.npz``.

Top-1 accuracy is always printed as ``100 - error`` (both rounded from the
same error value) so that the two columns sum to 100.00% identically.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TABLE_DIR = Path("report/tables")
CANONICAL_PATH = Path("results/canonical_metrics.json")

_CANONICAL: dict | None = None


def canonical() -> dict:
    global _CANONICAL
    if _CANONICAL is None:
        _CANONICAL = json.loads(CANONICAL_PATH.read_text())
    return _CANONICAL


def run_row(run_id: str) -> dict | None:
    return canonical()["runs"].get(run_id)


def final_row(run_id: str) -> dict | None:
    run = run_row(run_id)
    return None if run is None else run["final"]


def fmt(value, digits: int = 2) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def pair(error: float, digits: int = 2) -> tuple[str, str]:
    """Return (top1, error) strings that sum to 100.00 by construction."""
    error_s = fmt(error, digits)
    top1_s = fmt(100.0 - float(error_s), digits)
    return top1_s, error_s


def targets_label(run_id: str) -> str:
    run = run_row(run_id)
    if run is None:
        return "--"
    if not run["protocol"].get("teacher_run_ids"):
        return "--"
    return "cached" if run["protocol"]["cached_targets"] else "on-the-fly"


def write_table(name: str, content: str) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    (TABLE_DIR / f"{name}.tex").write_text(content)
    print(f"wrote {TABLE_DIR / f'{name}.tex'}")


def phase1_table() -> None:
    rows = [
        ("DenseNet-40", "Single model", "p1_dn40_single_s300", 24.42),
        ("DenseNet-40", "NoCycle ensemble", "p1_dn40_nocycle_s300", 24.63),
        ("DenseNet-40", "SingleCycle ensemble", "p1_dn40_singlecycle_s300", 22.51),
        ("DenseNet-40", r"Snapshot ($\alpha_0=0.1$)", "p1_dn40_snap_a01_s300", 23.34),
        ("DenseNet-40", r"Snapshot ($\alpha_0=0.2$)", "p1_dn40_snap_a02_s300", 21.93),
        ("Wide-ResNet-32-4", "Single model", "p1_wrn_single_s200", 23.55),
        ("Wide-ResNet-32-4", "NoCycle ensemble", "p1_wrn_nocycle_s200", 22.81),
        ("Wide-ResNet-32-4", "SingleCycle ensemble", "p1_wrn_singlecycle_s200", 21.38),
        ("Wide-ResNet-32-4", r"Snapshot ($\alpha_0=0.1$)", "p1_wrn_snap_a01_s200", 21.26),
        ("Wide-ResNet-32-4", r"Snapshot ($\alpha_0=0.2$)", "p1_wrn_snap_a02_s200", 21.56),
        ("DenseNet-100", r"Snapshot ($\alpha_0=0.1$, bs=32, $B=150$)", "p1_dn100_snap_a02_s150", 17.41),
    ]
    lines = [
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"Model & Method & Reference (\%) & Ours (\%) & $\Delta$ (pp) & Params (M) \\",
        r"\midrule",
    ]
    for arch, method, run_id, reference in rows:
        run = run_row(run_id)
        if run is None:
            continue
        actual = run["final"]["test_error"]
        lines.append(
            f"{arch} & {method} & {reference:.2f} & {actual:.2f} & "
            f"{actual - reference:+.2f} & {run['params']/1e6:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("phase1_reproduction", "\n".join(lines) + "\n")


def kd_table() -> None:
    configurations = [
        ("ResNet-20", "Scratch", "p2_rn20_scratch"),
        ("ResNet-20", "Single-KD DenseNet-40", "p2_rn20_kd_dn40"),
        ("ResNet-20", "Snapshot-KD DenseNet-40", "p2_rn20_snapkd_dn40"),
        ("ResNet-20", "Snapshot-KD DenseNet-40 (static-cache control)", "p2_rn20_snapkd_dn40_cached"),
        ("ResNet-20", "Single-KD WRN-32-4", "p2_rn20_kd_wrn"),
        ("ResNet-20", "Snapshot-KD WRN-32-4", "p2_rn20_snapkd_wrn"),
        ("ResNet-20", "Single-KD DenseNet-100", "p2_rn20_kd_dn100"),
        ("ResNet-20", "Snapshot-KD DenseNet-100", "p2_rn20_snapkd_dn100"),
        ("MobileNetV2", "Scratch", "p2_mbv2_scratch"),
        ("MobileNetV2", "Single-KD DenseNet-40", "p2_mbv2_kd_dn40"),
        ("MobileNetV2", "Snapshot-KD DenseNet-40", "p2_mbv2_snapkd_dn40"),
        ("MobileNetV2", "Single-KD WRN-32-4", "p2_mbv2_kd_wrn"),
        ("MobileNetV2", "Snapshot-KD WRN-32-4", "p2_mbv2_snapkd_wrn"),
        ("MobileNetV2", "Single-KD DenseNet-100", "p2_mbv2_kd_dn100"),
        ("MobileNetV2", "Snapshot-KD DenseNet-100", "p2_mbv2_snapkd_dn100"),
    ]
    lines = [
        r"\begin{tabular}{@{}llcrrrr@{}}",
        r"\toprule",
        r"Student & Supervision & Targets & Test error (\%) & Top-5 acc. (\%) & NLL & ECE (\%) \\",
        r"\midrule",
    ]
    for student, regime, run_id in configurations:
        row = final_row(run_id)
        if row is None:
            continue
        lines.append(
            f"{student} & {regime} & {targets_label(run_id)} & {fmt(row['test_error'])} & "
            f"{fmt(row['test_top5'])} & {fmt(row['test_nll'], 3)} & {fmt(row['test_ece'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("kd_matrix", "\n".join(lines) + "\n")


def ablation_tables() -> None:
    lines = [
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"$M$ & Ensemble error (\%) & Mean snapshot error (\%) & Ensemble NLL & Params (M) \\",
        r"\midrule",
    ]
    for m in [2, 4, 6, 8, 10]:
        run_id = "p1_dn40_snap_a02_s300" if m == 6 else f"p4_dn40_snap_m{m}"
        run = run_row(run_id)
        if run is None:
            continue
        ensemble = run["final"]
        mean_snapshot = sum(item["test_error"] for item in run["individual"].values()) / len(run["individual"])
        lines.append(
            f"{m} & {fmt(ensemble['test_error'])} & {fmt(mean_snapshot)} & "
            f"{fmt(ensemble['test_nll'], 3)} & {run['params']/1e6:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("ablation_cycles", "\n".join(lines) + "\n")

    lines = [
        r"\begin{tabular}{rrrr}",
        r"\toprule",
        r"$\alpha_0$ & Ensemble error (\%) & Mean snapshot error (\%) & Ensemble NLL \\",
        r"\midrule",
    ]
    for tag, run_id in [
        ("0.05", "p4_dn40_snap_a005"),
        ("0.10", "p1_dn40_snap_a01_s300"),
        ("0.20", "p1_dn40_snap_a02_s300"),
        ("0.30", "p4_dn40_snap_a03"),
    ]:
        run = run_row(run_id)
        if run is None:
            continue
        ensemble = run["final"]
        mean_snapshot = sum(item["test_error"] for item in run["individual"].values()) / len(run["individual"])
        lines.append(f"{tag} & {fmt(ensemble['test_error'])} & {fmt(mean_snapshot)} & {fmt(ensemble['test_nll'], 3)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("ablation_restart_lr", "\n".join(lines) + "\n")

    lines = [
        r"\begin{tabular}{rrrr}",
        r"\toprule",
        r"Budget $B$ & Snapshot ensemble error (\%) & SingleCycle error (\%) & Snapshot NLL \\",
        r"\midrule",
    ]
    for budget in [60, 120, 180, 240, 300]:
        snap_run = "p1_dn40_snap_a01_s300" if budget == 300 else f"p4_dn40_snap_b{budget}"
        cycle_run = "p1_dn40_singlecycle_s300" if budget == 300 else f"p4_dn40_singlecycle_b{budget}"
        snap = final_row(snap_run)
        cycle = final_row(cycle_run)
        if snap is None and cycle is None:
            continue
        lines.append(
            f"{budget} & {fmt(snap['test_error'] if snap else None)} & "
            f"{fmt(cycle['test_error'] if cycle else None)} & "
            f"{fmt(snap['test_nll'] if snap else None, 3)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("ablation_budget", "\n".join(lines) + "\n")


def kd_hyperparameter_tables() -> None:
    lines = [
        r"\begin{tabular}{rrrr}",
        r"\toprule",
        r"Temperature $T$ & Test error (\%) & NLL & ECE (\%) \\",
        r"\midrule",
    ]
    for temperature in [1, 2, 4, 8, 16]:
        run_id = "p2_rn20_kd_wrn" if temperature == 4 else f"p4_kd_wrn_rn20_T{temperature}"
        row = final_row(run_id)
        if row is None:
            continue
        lines.append(f"{temperature} & {fmt(row['test_error'])} & {fmt(row['test_nll'], 3)} & {fmt(row['test_ece'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("ablation_temperature", "\n".join(lines) + "\n")

    lines = [
        r"\begin{tabular}{rrrr}",
        r"\toprule",
        r"Loss weight $\gamma$ & Test error (\%) & NLL & ECE (\%) \\",
        r"\midrule",
    ]
    for tag, gamma in [("01", 0.1), ("03", 0.3), ("05", 0.5), ("07", 0.7), ("09", 0.9)]:
        run_id = "p2_rn20_kd_wrn" if gamma == 0.9 else f"p4_kd_wrn_rn20_g{tag}"
        row = final_row(run_id)
        if row is None:
            continue
        lines.append(f"{gamma:.1f} & {fmt(row['test_error'])} & {fmt(row['test_nll'], 3)} & {fmt(row['test_ece'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("ablation_gamma", "\n".join(lines) + "\n")


def modifications_table() -> None:
    rows = [
        ("Uniform probability (on-the-fly baseline)", "p2_rn20_snapkd_dn40"),
        ("Uniform probability (cached baseline)", "p2_rn20_snapkd_dn40_cached"),
        ("Logit average", "p5_rn20_agg_logit"),
        ("Validation-weighted", "p5_rn20_agg_valweighted"),
        ("Inverse-entropy weighted", "p5_rn20_agg_inventropy"),
        ("Logit standardisation + uniform", "p5_rn20_logitstd_prob"),
        ("DKD (0.45 TCKD / 0.45 NCKD)", "p5_rn20_dkd_5050"),
        ("DKD (0.225 TCKD / 0.675 NCKD)", "p5_rn20_dkd_2575"),
        ("Logit standardisation + DKD", "p5_rn20_logitstd_dkd"),
        ("SWA (one model, DenseNet-40)", "p5_dn40_swa"),
        ("SWA-trained KD student (ResNet-20)", "p5_rn20_swa_kd"),
    ]
    lines = [
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"Target rule / student & Targets & Top-1 (\%) & Error (\%) & NLL & ECE (\%) \\",
        r"\midrule",
    ]
    for label, run_id in rows:
        row = final_row(run_id)
        if row is None:
            continue
        top1, error = pair(row["test_error"])
        lines.append(
            f"{label} & {targets_label(run_id)} & {top1} & {error} & "
            f"{fmt(row['test_nll'], 3)} & {fmt(row['test_ece'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("modifications", "\n".join(lines) + "\n")


def efficiency_table() -> None:
    path = Path("results/efficiency.json")
    if not path.exists():
        return
    payload = json.loads(path.read_text())
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & Params (M) & MACs (G) & Latency b1 (ms) & Latency b64 (ms) & Peak VRAM (MB) \\",
        r"\midrule",
    ]
    for row in payload["models"]:
        lines.append(
            f"{row['label']} & {row['params']/1e6:.2f} & {row['macs_forward']/1e9:.2f} & "
            f"{row['latency_b1_ms']:.2f} & {row['latency_b64_ms']:.2f} & "
            f"{row['inference_peak_vram_mb']:.0f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("efficiency", "\n".join(lines) + "\n")


def calibration_table() -> None:
    rows = [
        ("DenseNet-40 single", "p1_dn40_single_s300"),
        ("DenseNet-40 snapshot ensemble", "p1_dn40_snap_a02_s300"),
        ("ResNet-20 scratch", "p2_rn20_scratch"),
        ("ResNet-20 single-KD", "p2_rn20_kd_dn40"),
        ("ResNet-20 snapshot-KD", "p2_rn20_snapkd_dn40"),
    ]
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & Top-1 (\%) & Top-5 (\%) & NLL & ECE (\%) & Mean confidence (\%) \\",
        r"\midrule",
    ]
    for label, run_id in rows:
        row = final_row(run_id)
        if row is None:
            continue
        top1, _ = pair(row["test_error"])
        lines.append(
            f"{label} & {top1} & {fmt(row['test_top5'])} & {fmt(row['test_nll'], 3)} & "
            f"{fmt(row['test_ece'])} & {fmt(row['mean_confidence'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("calibration", "\n".join(lines) + "\n")


def low_data_table() -> None:
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Training fraction & Scratch error (\%) & Snapshot-KD error (\%) & Gain (pp) \\",
        r"\midrule",
    ]
    for fraction, tag in [(0.1, "10"), (0.25, "25"), (1.0, "")]:
        scratch_id = "p2_rn20_scratch" if not tag else f"p2_low{tag}_scratch"
        kd_id = "p2_rn20_snapkd_dn40" if not tag else f"p2_low{tag}_snapkd"
        scratch = final_row(scratch_id)
        kd = final_row(kd_id)
        if scratch is None or kd is None:
            continue
        gain = scratch["test_error"] - kd["test_error"]
        lines.append(
            f"{fraction:.2f} & {fmt(scratch['test_error'])} & "
            f"{fmt(kd['test_error'])} & {gain:+.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("low_data", "\n".join(lines) + "\n")


def architectures_table() -> None:
    from snapshotkd.models import build_model, count_parameters

    rows = [
        ("DenseNet-40", "DenseNet", r"$L=40$, $k=12$, no bottleneck", "teacher; ablation workhorse", "densenet40"),
        ("Wide-ResNet-32-4", "Wide-ResNet", "depth 32, widen factor 4", "medium teacher", "wrn32_4"),
        ("DenseNet-100", "DenseNet", r"$L=100$, $k=24$, no bottleneck", "high-capacity teacher", "densenet100"),
        ("CIFAR ResNet-20", "ResNet", "depth 20, widths 16/32/64", "compact residual student", "resnet20"),
        ("CIFAR MobileNetV2", "MobileNetV2", "width 1.0, stride-1 stem", "cross-architecture student", "mobilenetv2"),
    ]
    lines = [
        r"\begin{tabular}{@{}lllrr@{}}",
        r"\toprule",
        r"Model & Family & Configuration & Role & Parameters \\",
        r"\midrule",
    ]
    for model, family, configuration, role, key in rows:
        params = count_parameters(build_model(key))
        lines.append(f"{model} & {family} & {configuration} & {role} & {params:,} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_table("architectures", "\n".join(lines) + "\n")


def main() -> None:
    if not CANONICAL_PATH.exists():
        raise SystemExit(
            "results/canonical_metrics.json is missing; run scripts/reconcile_metrics.py first."
        )
    architectures_table()
    phase1_table()
    kd_table()
    ablation_tables()
    kd_hyperparameter_tables()
    efficiency_table()
    calibration_table()
    modifications_table()
    low_data_table()


if __name__ == "__main__":
    main()
