"""Compare reproduced CIFAR-100 errors with the published Table 1 values."""

from __future__ import annotations

import json
from pathlib import Path

TARGETS = {
    "p1_dn40_single_s300": ("DenseNet-40", "Single model", 24.42),
    "p1_dn40_nocycle_s300": ("DenseNet-40", "NoCycle", 24.63),
    "p1_dn40_singlecycle_s300": ("DenseNet-40", "SingleCycle", 22.51),
    "p1_dn40_snap_a01_s300": ("DenseNet-40", "Snapshot a0=0.1", 23.34),
    "p1_dn40_snap_a02_s300": ("DenseNet-40", "Snapshot a0=0.2", 21.93),
    "p1_wrn_single_s200": ("WRN-32-4", "Single model", 23.55),
    "p1_wrn_nocycle_s200": ("WRN-32-4", "NoCycle", 22.81),
    "p1_wrn_singlecycle_s200": ("WRN-32-4", "SingleCycle", 21.38),
    "p1_wrn_snap_a01_s200": ("WRN-32-4", "Snapshot a0=0.1", 21.26),
    "p1_wrn_snap_a02_s200": ("WRN-32-4", "Snapshot a0=0.2", 21.56),
    "p1_dn100_snap_a02_s150": ("DenseNet-100", "Snapshot a0=0.2 (compute-limited)", 17.41),
}


def main() -> None:
    rows = []
    for run_id, (arch, method, published) in TARGETS.items():
        path = Path("results/runs") / run_id / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text())
        fp32_path = Path("results/runs") / run_id / "eval" / "metrics_fp32.json"
        if False and fp32_path.exists():
            fp32 = json.loads(fp32_path.read_text())
            if run_id.startswith("p1_dn40_single") or run_id.startswith("p1_wrn_single"):
                actual = fp32["individual"]["final"]["test_error"]
            else:
                actual = fp32["last_m"][-1]["test_error"]
        elif summary.get("mode") == "single":
            actual = summary["individual"]["final"]["test_error"]
        else:
            actual = summary["last_m"][-1]["test_error"]
        rows.append(
            {
                "run_id": run_id,
                "architecture": arch,
                "method": method,
                "published_error": published,
                "actual_error": actual,
                "delta_pp": actual - published,
                "within_1pp": abs(actual - published) <= 1.0,
                "config": summary["config"],
            }
        )
    output = Path("results/reproduction_check.json")
    output.write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        flag = "OK" if row["within_1pp"] else "CHECK"
        print(
            f"{flag:5s} {row['architecture']:12s} {row['method']:38s} "
            f"published={row['published_error']:5.2f} actual={row['actual_error']:5.2f} "
            f"delta={row['delta_pp']:+.2f}"
        )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
