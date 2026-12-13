"""Replace selected hand-written tables in report.tex with generated includes."""

from __future__ import annotations

from pathlib import Path

TABLES = {
    "tab:architectures": "tables/architectures",
    "tab:reproduction": "tables/phase1_reproduction",
    "tab:calibration": "tables/calibration",
    "tab:cost": "tables/efficiency",
    "tab:diversity": "tables/diversity",
    "tab:errors": "tables/errors",
    "tab:modifications": "tables/modifications",
}


def replace_tabular(text: str, label: str, include: str) -> str:
    marker = f"\\label{{{label}}}"
    if marker not in text:
        print(f"label {label} not found")
        return text
    index = text.index(marker)
    start = text.rindex("\\begin{table}", 0, index)
    end = text.index("\\end{table}", index) + len("\\end{table}")
    block = text[start:end]
    if "\\begin{tabular}" not in block:
        return text
    tab_start = block.index("\\begin{tabular}")
    tab_end = block.index("\\end{tabular}") + len("\\end{tabular}")
    block = block[:tab_start] + f"\\input{{{include}}}" + block[tab_end:]
    return text[:start] + block + text[end:]


def main() -> None:
    path = Path("report/report.tex")
    text = path.read_text()
    efficiency = Path("report/tables/efficiency.tex")
    if not efficiency.exists():
        efficiency.write_text(
            "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n"
            "Model & Params (M) & FLOPs (G) & Latency b1 (ms) & Latency b64 (ms) & Peak VRAM (MB) \\\\\n"
            "\\midrule\n\\bottomrule\n\\end{tabular}\n"
        )
    for label, include in TABLES.items():
        text = replace_tabular(text, label, include)
    path.write_text(text)
    print("integrated generated tables")


if __name__ == "__main__":
    main()
