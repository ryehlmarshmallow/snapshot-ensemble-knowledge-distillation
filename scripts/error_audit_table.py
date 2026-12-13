"""Intra- versus inter-superclass error table."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import load_logits, superclass_breakdown
from snapshotkd.metrics import ensemble_logits


def aggregate(run_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = Path("results/runs") / run_id / "eval" / "test_logits.npz"
    if not path.exists():
        return None
    logits, labels = load_logits(run_id)
    keys = sorted(logits)
    if len(keys) == 1:
        return logits[keys[0]], labels
    return ensemble_logits([logits[key] for key in keys], mode="prob"), labels


def main() -> None:
    rows = [
        ("Single teacher", "p1_dn40_single_s300"),
        ("Snapshot ensemble", "p1_dn40_snap_a02_s300"),
        ("Snapshot-KD student", "p2_rn20_snapkd_dn40"),
    ]
    payload = {}
    lines = [
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Model & Intra errors & Intra rate (\%) & Inter errors & Inter rate (\%) \\",
        r"\midrule",
    ]
    for label, run_id in rows:
        data = aggregate(run_id)
        if data is None:
            continue
        breakdown = superclass_breakdown(*data)
        payload[run_id] = breakdown
        lines.append(
            f"{label} & {breakdown['intra_superclass']} & "
            f"{breakdown['intra_superclass']/breakdown['n']*100:.2f} & "
            f"{breakdown['inter_superclass']} & "
            f"{breakdown['inter_superclass']/breakdown['n']*100:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path("report/tables").mkdir(parents=True, exist_ok=True)
    Path("report/tables/errors.tex").write_text("\n".join(lines) + "\n")
    Path("results/analysis").mkdir(parents=True, exist_ok=True)
    Path("results/analysis/error_audit.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote report/tables/errors.tex")


if __name__ == "__main__":
    main()
