"""Regenerate the run table inside PROGRESS.md from results/all_runs.csv."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

START = "<!-- RUN_TABLE_START -->"
END = "<!-- RUN_TABLE_END -->"


def main() -> None:
    progress = Path("PROGRESS.md")
    table_path = Path("results/all_runs.csv")
    if not table_path.exists():
        print("results/all_runs.csv missing; run scripts/collect_results.py first")
        return
    frame = pd.read_csv(table_path)
    columns = [
        column
        for column in [
            "run_id",
            "arch",
            "mode",
            "regime",
            "params",
            "ensemble_error",
            "ensemble_top1",
            "wall_time_s",
        ]
        if column in frame.columns
    ]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if pd.isna(value):
                cells.append("--")
            elif column == "params":
                cells.append(f"{int(value):,}")
            elif column == "wall_time_s":
                cells.append(f"{value/60:.1f} min")
            elif isinstance(value, float):
                cells.append(f"{value:.2f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")

    text = progress.read_text()
    if START not in text or END not in text:
        print("markers missing in PROGRESS.md")
        return
    prefix, remainder = text.split(START, 1)
    _, suffix = remainder.split(END, 1)
    progress.write_text(prefix + START + "\n\n" + "\n".join(lines) + "\n\n" + END + suffix)
    print(f"updated PROGRESS.md with {len(frame)} runs")


if __name__ == "__main__":
    main()
