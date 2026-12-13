"""Select KD temperature and loss weight on validation, not on test."""

from __future__ import annotations

import json
from pathlib import Path

RUN_DIR = Path("results/runs")


def load(run_id: str) -> dict | None:
    path = RUN_DIR / run_id / "summary.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    row = payload["individual"]["final"]
    return {
        "run_id": run_id,
        "val_top1": row["val_top1"],
        "test_top1": row["test_top1"],
        "test_error": row["test_error"],
        "test_nll": row["test_nll"],
        "test_ece": row["test_ece"],
        "config": payload["config"],
    }


def main() -> None:
    temperatures = []
    for T in [1, 2, 4, 8, 16]:
        run_id = "p2_rn20_kd_wrn" if T == 4 else f"p4_kd_wrn_rn20_T{T}"
        row = load(run_id)
        if row:
            row["temperature"] = T
            temperatures.append(row)
    gammas = []
    for tag, gamma in [("01", 0.1), ("03", 0.3), ("05", 0.5), ("07", 0.7), ("09", 0.9)]:
        run_id = "p2_rn20_kd_wrn" if gamma == 0.9 else f"p4_kd_wrn_rn20_g{tag}"
        row = load(run_id)
        if row:
            row["gamma"] = gamma
            gammas.append(row)
    best_temperature = max(temperatures, key=lambda row: row["val_top1"]) if temperatures else None
    best_gamma = max(gammas, key=lambda row: row["val_top1"]) if gammas else None
    output = {
        "temperature_sweep": temperatures,
        "gamma_sweep": gammas,
        "best_temperature": best_temperature,
        "best_gamma": best_gamma,
    }
    path = Path("results/analysis/kd_selection.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
