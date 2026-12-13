"""Build one structured JSON with every number needed by the report and slides."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import canonical_run

RUN_DIR = Path("results/runs")


def load(run_id: str) -> dict | None:
    """Return the canonical deployment row for a run.

    Metrics come from ``results/canonical_metrics.json`` (single source of
    truth rebuilt from the cached test logits), while wall-clock and memory
    metadata are read from the run's ``summary.json``.
    """
    canonical = canonical_run(run_id)
    if canonical is None:
        return None
    path = RUN_DIR / run_id / "summary.json"
    payload = json.loads(path.read_text()) if path.exists() else {}
    row = dict(canonical["final"])
    row["members"] = len(canonical["checkpoints"])
    row["params"] = canonical["params"]
    row["wall_time_s"] = payload.get("wall_time_s")
    row["peak_vram_mb"] = payload.get("peak_vram_mb")
    row["arch"] = canonical.get("arch")
    row["mode"] = canonical.get("mode")
    row["regime"] = canonical.get("mode")
    row["targets_cached"] = canonical["protocol"].get("cached_targets")
    row["config"] = canonical.get("config")
    return row


GROUPS = {
    "phase1": [
        "p1_dn40_single_s300", "p1_dn40_nocycle_s300", "p1_dn40_singlecycle_s300",
        "p1_dn40_snap_a01_s300", "p1_dn40_snap_a02_s300",
        "p1_dn40_true_s300_seed1", "p1_dn40_true_s300_seed2",
        "p1_wrn_single_s200", "p1_wrn_nocycle_s200", "p1_wrn_singlecycle_s200",
        "p1_wrn_snap_a01_s200", "p1_wrn_snap_a02_s200",
        "p1_dn100_snap_a02_s150",
    ],
    "kd": [
        "p2_rn20_scratch", "p2_rn20_kd_dn40", "p2_rn20_snapkd_dn40",
        "p2_rn20_kd_wrn", "p2_rn20_snapkd_wrn", "p2_rn20_snapkd_dn40_cached",
        "p2_rn20_kd_dn100", "p2_rn20_snapkd_dn100",
        "p2_mbv2_scratch", "p2_mbv2_kd_dn40", "p2_mbv2_snapkd_dn40",
        "p2_mbv2_kd_wrn", "p2_mbv2_snapkd_wrn",
        "p2_mbv2_kd_dn100", "p2_mbv2_snapkd_dn100",
    ],
    "low_data": [
        "p2_low10_scratch", "p2_low10_snapkd", "p2_low25_scratch", "p2_low25_snapkd",
    ],
    "ablations": [
        "p4_dn40_snap_m2", "p4_dn40_snap_m4", "p4_dn40_snap_m8", "p4_dn40_snap_m10",
        "p4_dn40_snap_a005", "p4_dn40_snap_a03",
        "p4_dn40_snap_b60", "p4_dn40_snap_b120", "p4_dn40_snap_b180", "p4_dn40_snap_b240",
        "p4_dn40_singlecycle_b60", "p4_dn40_singlecycle_b120",
        "p4_dn40_singlecycle_b180", "p4_dn40_singlecycle_b240",
        "p4_kd_wrn_rn20_T1", "p4_kd_wrn_rn20_T2", "p4_kd_wrn_rn20_T8", "p4_kd_wrn_rn20_T16",
        "p4_kd_wrn_rn20_g01", "p4_kd_wrn_rn20_g03", "p4_kd_wrn_rn20_g05", "p4_kd_wrn_rn20_g07",
    ],
    "modifications": [
        "p2_rn20_snapkd_dn40", "p5_rn20_agg_logit", "p5_rn20_agg_valweighted",
        "p5_rn20_agg_inventropy", "p5_rn20_logitstd_prob", "p5_rn20_dkd_5050",
        "p5_rn20_dkd_2575", "p5_rn20_logitstd_dkd", "p5_dn40_swa", "p5_rn20_swa_kd",
    ],
}

GROUP_LABELS = {
    "phase1": "Phase 1: snapshot ensemble reproduction",
    "kd": "Phase 2: compact-student distillation",
    "low_data": "Phase 2: low-data regularization check",
    "ablations": "Phase 4: ablations",
    "modifications": "Phase 5: proposed modifications and SWA",
}


def main() -> None:
    output: dict = {"environment": {}, "groups": {}}
    for group, run_ids in GROUPS.items():
        runs = {}
        for run_id in run_ids:
            row = load(run_id)
            if row is not None:
                runs[run_id] = row
        output["groups"][group] = {"label": GROUP_LABELS[group], "runs": runs}
    efficiency = Path("results/efficiency.json")
    if efficiency.exists():
        output["efficiency"] = json.loads(efficiency.read_text())
    true_ensemble = Path("results/analysis/true_ensemble.json")
    if true_ensemble.exists():
        output["true_ensemble"] = json.loads(true_ensemble.read_text())
    for name in ["failure_audit", "phase1_diagnostics"]:
        path = Path("results/analysis") / f"{name}.json"
        if path.exists():
            output.setdefault("diagnostics", {})[name] = json.loads(path.read_text())

    path = Path("results/report_numbers.json")
    path.write_text(json.dumps(output, indent=2, default=float) + "\n")
    total = sum(len(group["runs"]) for group in output["groups"].values())
    print(f"wrote {path} with {total} completed runs")


if __name__ == "__main__":
    main()
