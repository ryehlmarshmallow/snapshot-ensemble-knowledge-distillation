"""Calibration table computed from the canonical metric table.

Historically this script preferred ``test_logits_fp32.npz`` when a float32
re-evaluation happened to exist, which mixed precision across rows.  It now
reads ``results/canonical_metrics.json``, which rebuilds every metric from the
same saved test logits (bf16-autocast evaluation) with one prediction rule.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.analysis import load_logits, metric_row
from snapshotkd.metrics import ensemble_logits

ROWS = [
    ("DenseNet-40 single", "p1_dn40_single_s300", "single"),
    ("DenseNet-40 snapshot ensemble", "p1_dn40_snap_a02_s300", "ensemble"),
    ("ResNet-20 scratch", "p2_rn20_scratch", "single"),
    ("ResNet-20 single-KD", "p2_rn20_kd_dn40", "single"),
    ("ResNet-20 snapshot-KD", "p2_rn20_snapkd_dn40", "single"),
]


def main() -> None:
    from snapshotkd.analysis import canonical_final

    payload = {}
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & Top-1 (\%) & Top-5 (\%) & NLL & ECE (\%) & Mean confidence (\%) \\",
        r"\midrule",
    ]
    for label, run_id, mode in ROWS:
        row = canonical_final(run_id)
        if row is None:
            continue
        top1 = 100.0 - float(f"{row['test_error']:.2f}")
        payload[run_id] = row
        lines.append(
            f"{label} & {top1:.2f} & {row['test_top5']:.2f} & {row['test_nll']:.3f} & "
            f"{row['test_ece']:.2f} & {row['mean_confidence']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    table_dir = Path("report/tables")
    table_dir.mkdir(parents=True, exist_ok=True)
    (table_dir / "calibration.tex").write_text("\n".join(lines) + "\n")
    output = Path("results/analysis/calibration.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    print(f"wrote {table_dir / 'calibration.tex'} and {output}")


if __name__ == "__main__":
    main()
