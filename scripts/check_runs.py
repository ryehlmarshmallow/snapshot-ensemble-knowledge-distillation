"""Sanity-check every completed run and list the planned runs still missing."""

from __future__ import annotations

import json
from pathlib import Path

from build_summary import GROUPS

RUN_DIR = Path("results/runs")


def main() -> None:
    missing: list[str] = []
    problems: list[str] = []
    for group, run_ids in GROUPS.items():
        print(f"\n[{group}]")
        for run_id in run_ids:
            path = RUN_DIR / run_id / "summary.json"
            if not path.exists():
                missing.append(run_id)
                print(f"  MISSING  {run_id}")
                continue
            payload = json.loads(path.read_text())
            members = payload["checkpoints"]
            if payload.get("last_m") and len(payload["last_m"]) != len(members):
                problems.append(f"{run_id}: last_m length mismatch")
            if set(payload["individual"]) != set(members):
                problems.append(f"{run_id}: individual keys mismatch")
            test_error = payload["last_m"][-1]["test_error"] if payload.get("last_m") else payload["individual"]["final"]["test_error"]
            if not (0.0 <= test_error <= 100.0):
                problems.append(f"{run_id}: implausible test error {test_error}")
            val_error = 100.0 - max(item["val_top1"] for item in payload["individual"].values())
            gap = abs(test_error - val_error)
            status = "OK" if gap < 6.0 else "GAP"
            print(
                f"  {status:6s} {run_id:34s} members={len(members)} "
                f"test_err={test_error:5.2f} best_val_err={val_error:5.2f} "
                f"time={payload.get('wall_time_s', 0)/60:5.1f}min"
            )
            if gap >= 6.0:
                problems.append(f"{run_id}: validation/test gap {gap:.2f}pp")
    print(f"\n{len(missing)} missing runs, {len(problems)} consistency problems")
    for problem in problems:
        print(f"  - {problem}")


if __name__ == "__main__":
    main()
