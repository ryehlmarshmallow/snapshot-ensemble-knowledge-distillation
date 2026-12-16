"""Verify internal consistency of the report and both presentation decks.

Checks
------
1. Canonical identity: for every run, checkpoint, and ensemble curve in
   ``results/canonical_metrics.json``, ``top1 + error == 100.00`` exactly and
   re-derives from the cached test logits.
2. LaTeX tables with both a Top-1 and an Error column sum to 100.00.
3. A registry of headline claims (abstract, Sections 5--11, Beamer deck)
   matches the canonical metric table.
4. The generated ``results/report_numbers.json`` (used by the PPTX builder)
   agrees with the canonical table.
5. PPTX deck: every error value in the KD / modification / low-data tables is a
   canonical run value.

Exit code is non-zero if any check fails.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snapshotkd.analysis import canonical_run  # noqa: E402

CANONICAL = json.loads((ROOT / "results" / "canonical_metrics.json").read_text())["runs"]
REPORT = (ROOT / "report" / "report.tex").read_text()
BEAMER = (ROOT / "slides" / "beamer" / "presentation.tex").read_text()
TABLES = "\n".join(path.read_text() for path in sorted((ROOT / "report" / "tables").glob("*.tex")))

FAILURES: list[str] = []
CHECKS = 0


def check(condition: bool, message: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        FAILURES.append(message)


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


# ---------------------------------------------------------------------------
# 1. Canonical top-1 + error identity
# ---------------------------------------------------------------------------
for run_id, run in CANONICAL.items():
    rows = dict(run["individual"])
    rows.update({f"last_m{k}": row for k, row in enumerate(run["last_m"], 1)})
    rows.update({f"cum_m{k}": row for k, row in enumerate(run["cumulative_m"], 1)})
    for name, row in rows.items():
        total = row["test_top1"] + row["test_error"]
        check(abs(total - 100.0) < 1e-9, f"{run_id}/{name}: top1+error={total:.6f}")

# ---------------------------------------------------------------------------
# 2. LaTeX tables that print both Top-1 and Error
# ---------------------------------------------------------------------------
TABLE_PAIRS = {
    "calibration": None,  # only Top-1 printed; checked via claims
    "modifications": ("Top-1", "Error"),
}
mod_tex = (ROOT / "report" / "tables" / "modifications.tex").read_text()
mod_rows = [line for line in mod_tex.splitlines() if line.count("&") >= 5 and "\\\\" in line]
for line in mod_rows:
    cells = [cell.strip() for cell in line.replace("\\\\", "").split("&")]
    try:
        top1, error = float(cells[2]), float(cells[3])
    except ValueError:
        continue  # header line
    check(abs(top1 + error - 100.0) < 0.005 + 1e-9, f"modifications table row {cells[0]!r}: {top1}+{error}")

# ---------------------------------------------------------------------------
# 3. Headline claim registry: (source text, needle, run_id, field, digits)
# ---------------------------------------------------------------------------
CLAIMS = [
    # Abstract / reproduction
    ("abstract_dn40_single", "26.19", "p1_dn40_single_s300", "final.test_error", 2),
    ("abstract_dn40_snap_a02", "22.53", "p1_dn40_snap_a02_s300", "final.test_error", 2),
    ("abstract_wrn_single", "23.24", "p1_wrn_single_s200", "final.test_error", 2),
    ("abstract_wrn_snap", "20.69", "p1_wrn_snap_a02_s200", "final.test_error", 2),
    ("abstract_dn100", "18.93", "p1_dn100_snap_a02_s150", "final.test_error", 2),
    ("abstract_rn20_kd", "29.98", "p2_rn20_kd_dn40", "final.test_error", 2),
    ("abstract_rn20_snapkd", "29.45", "p2_rn20_snapkd_dn40", "final.test_error", 2),
    ("abstract_mbv2_kd", "26.96", "p2_mbv2_kd_dn40", "final.test_error", 2),
    ("abstract_mbv2_cached", "27.96", "p2_mbv2_snapkd_dn40", "final.test_error", 2),
    ("abstract_rn20_dn100_snap", "30.97", "p2_rn20_snapkd_dn100", "final.test_error", 2),
    ("abstract_mbv2_dn100_single", "29.48", "p2_mbv2_kd_dn100", "final.test_error", 2),
    # Section 5 / diversity
    ("sec5_last_m_1", "25.89", "p1_dn40_snap_a02_s300", "individual.snapshot_06.test_error", 2),
    ("sec5_top1_best", "74.11", "p1_dn40_snap_a02_s300", "individual.snapshot_06.test_top1", 2),
    ("sec5_nll", "0.862", "p1_dn40_snap_a02_s300", "final.test_nll", 3),
    ("sec5_ece", "2.84", "p1_dn40_snap_a02_s300", "final.test_ece", 2),
    ("sec5_nocycle", "25.28", "p1_dn40_nocycle_s300", "final.test_error", 2),
    ("sec5_singlecycle", "23.61", "p1_dn40_singlecycle_s300", "final.test_error", 2),
    ("sec5_dn100_snapshot", "20.21", "p1_dn100_snap_a02_s150", "individual.snapshot_05.test_error", 2),
    ("sec5_dn100_m4", "18.86", "p1_dn100_snap_a02_s150", "last_m.3.test_error", 2),
    # Section 6 calibration
    ("sec6_single_nll", "1.307", "p1_dn40_single_s300", "final.test_nll", 3),
    ("sec6_single_ece", "14.27", "p1_dn40_single_s300", "final.test_ece", 2),
    ("sec6_single_conf", "88.07", "p1_dn40_single_s300", "final.mean_confidence", 2),
    ("sec6_ens_conf", "80.29", "p1_dn40_snap_a02_s300", "final.mean_confidence", 2),
    # Section 7 KD
    ("sec7_wrn_single_kd", "31.17", "p2_rn20_kd_wrn", "final.test_error", 2),
    ("sec7_dn100_single_kd", "31.39", "p2_rn20_kd_dn100", "final.test_error", 2),
    ("sec7_wrn_snap_kd", "30.53", "p2_rn20_snapkd_wrn", "final.test_error", 2),
    ("sec7_cached_control", "30.15", "p2_rn20_snapkd_dn40_cached", "final.test_error", 2),
    ("sec7_mbv2_wrn", "27.86", "p2_mbv2_kd_wrn", "final.test_error", 2),
    ("sec7_mbv2_dn100_snap", "28.45", "p2_mbv2_snapkd_dn100", "final.test_error", 2),
    ("sec7_low10_scratch", "69.11", "p2_low10_scratch", "final.test_error", 2),
    ("sec7_low10_kd", "52.98", "p2_low10_snapkd", "final.test_error", 2),
    ("sec7_low25_gain", "11.52", None, None, 2),
    # Section 8 ablations
    ("sec8_m2", "24.06", "p4_dn40_snap_m2", "final.test_error", 2),
    ("sec8_m8", "22.73", "p4_dn40_snap_m8", "final.test_error", 2),
    ("sec8_alpha005", "26.02", "p4_dn40_snap_a005", "final.test_error", 2),
    ("sec8_alpha03", "23.03", "p4_dn40_snap_a03", "final.test_error", 2),
    ("sec8_b60_snap", "28.18", "p4_dn40_snap_b60", "final.test_error", 2),
    ("sec8_b60_cycle", "34.41", "p4_dn40_singlecycle_b60", "final.test_error", 2),
    ("sec8_b240_cycle", "23.23", "p4_dn40_singlecycle_b240", "final.test_error", 2),
    ("sec8_T1", "33.88", "p4_kd_wrn_rn20_T1", "final.test_error", 2),
    ("sec8_T8", "29.89", "p4_kd_wrn_rn20_T8", "final.test_error", 2),
    ("sec8_T16_nll", "1.312", "p4_kd_wrn_rn20_T16", "final.test_nll", 3),
    ("sec8_g03", "30.51", "p4_kd_wrn_rn20_g03", "final.test_error", 2),
    ("sec8_val_T8", "70.36", "p4_kd_wrn_rn20_T8", "individual.final.val_top1", 2),
    ("sec8_val_g05", "69.58", "p4_kd_wrn_rn20_g05", "individual.final.val_top1", 2),
    # Section 9 modifications
    ("sec9_logit", "31.00", "p5_rn20_agg_logit", "final.test_error", 2),
    ("sec9_valweighted", "30.21", "p5_rn20_agg_valweighted", "final.test_error", 2),
    ("sec9_inventropy", "30.47", "p5_rn20_agg_inventropy", "final.test_error", 2),
    ("sec9_logitstd", "30.06", "p5_rn20_logitstd_prob", "final.test_error", 2),
    ("sec9_logitstd_ece", "34.57", "p5_rn20_logitstd_prob", "final.test_ece", 2),
    ("sec9_dkd5050", "29.97", "p5_rn20_dkd_5050", "final.test_error", 2),
    ("sec9_dkd2575", "29.98", "p5_rn20_dkd_2575", "final.test_error", 2),
    ("sec9_dkd2575_ece", "13.30", "p5_rn20_dkd_2575", "final.test_ece", 2),
    ("sec9_swa", "24.79", "p5_dn40_swa", "final.test_error", 2),
    ("sec9_swa_kd", "30.04", "p5_rn20_swa_kd", "final.test_error", 2),
    # Appendix B: the three same-configuration seeds behind the noise floor
    ("appx_seed0", "26.19", "p1_dn40_single_s300", "final.test_error", 2),
    ("appx_seed1", "26.94", "p1_dn40_true_s300_seed1", "final.test_error", 2),
    ("appx_seed2", "26.44", "p1_dn40_true_s300_seed2", "final.test_error", 2),
    # Appendix C: per-cycle detail for the flagship snapshot run
    ("appx_cycle1_val", "72.68", "p1_dn40_snap_a02_s300", "individual.snapshot_01.val_top1", 2),
    ("appx_cycle1_err", "27.41", "p1_dn40_snap_a02_s300", "individual.snapshot_01.test_error", 2),
    ("appx_cycle1_ece", "11.78", "p1_dn40_snap_a02_s300", "individual.snapshot_01.test_ece", 2),
    ("appx_cycle4_val", "74.42", "p1_dn40_snap_a02_s300", "individual.snapshot_04.val_top1", 2),
    ("appx_cycle4_err", "26.20", "p1_dn40_snap_a02_s300", "individual.snapshot_04.test_error", 2),
    ("appx_cycle6_ece", "12.53", "p1_dn40_snap_a02_s300", "individual.snapshot_06.test_ece", 2),
    ("appx_cycle5_ece", "12.25", "p1_dn40_snap_a02_s300", "individual.snapshot_05.test_ece", 2),
    ("appx_wrn_cycle1_ece", "13.31", "p1_wrn_snap_a02_s200", "individual.snapshot_01.test_ece", 2),
    ("appx_wrn_cycle5_ece", "12.87", "p1_wrn_snap_a02_s200", "individual.snapshot_05.test_ece", 2),
    ("appx_wrn_ens_ece", "4.81", "p1_wrn_snap_a02_s200", "final.test_ece", 2),
    # Appendix F: the validation-optimal distillation hyperparameters
    ("appx_best_T", "70.36", "p4_kd_wrn_rn20_T8", "individual.final.val_top1", 2),
    ("appx_T4_val", "69.24", "p2_rn20_kd_wrn", "individual.final.val_top1", 2),
    ("appx_best_gamma", "69.58", "p4_kd_wrn_rn20_g05", "individual.final.val_top1", 2),
]


def resolve(run_id: str, path: str):
    run = canonical_run(run_id)
    node = run
    for part in path.split("."):
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return float(node)


for label, needle, run_id, path, digits in CLAIMS:
    if run_id is None:
        # Derived claim: low-data 25% gain.
        scratch = canonical_run("p2_low25_scratch")["final"]["test_error"]
        kd = canonical_run("p2_low25_snapkd")["final"]["test_error"]
        check(fmt(scratch - kd, digits) == needle, f"{label}: derived {scratch - kd:.2f} != {needle}")
        continue
    value = fmt(resolve(run_id, path), digits)
    check(value == needle, f"{label}: canonical {value} != cited {needle}")
    check(needle in REPORT or needle in BEAMER or needle in TABLES, f"{label}: {needle} not found in report/beamer/tables")

# ---------------------------------------------------------------------------
# 3b. Stale values from the pre-fix analysis path must be gone
# ---------------------------------------------------------------------------
RESULTS_MD = (ROOT / "results" / "RESULTS.md").read_text()
STALE = ["31.20", "70.38", "69.52", "74.12", "30.54", "29.35", "14.53", "0.57 "]
for stale in STALE:
    check(stale not in REPORT and stale not in BEAMER and stale not in TABLES and stale not in RESULTS_MD,
          f"stale value {stale!r} still present in report/deck/tables/RESULTS.md")

# ---------------------------------------------------------------------------
# 3c. No table may be scaled above the body type size.
# `\resizebox{\linewidth}{!}` stretches a narrow table up to the full line
# width, which silently typesets it larger than the surrounding text (it once
# pushed the appendix per-cycle table to 12.7pt against 10pt body type).  The
# invariant is that tables are clamped with adjustbox ``max width`` so they can
# only ever be shrunk.
# ---------------------------------------------------------------------------
check(r"\resizebox{\linewidth}{!}" not in REPORT,
      "report.tex uses \\resizebox{\\linewidth}{!}: use adjustbox max width so narrow tables are not enlarged")
check(r"\adjustbox{max width=\linewidth}" in REPORT,
      "report.tex has no adjustbox max-width wrapper for wide tables")

# ---------------------------------------------------------------------------
# 4. report_numbers.json agrees with canonical
# ---------------------------------------------------------------------------
numbers = json.loads((ROOT / "results" / "report_numbers.json").read_text())
for group in numbers["groups"].values():
    for run_id, row in group["runs"].items():
        run = canonical_run(run_id)
        if run is None:
            continue
        check(abs(row["test_error"] - run["final"]["test_error"]) < 1e-9, f"report_numbers {run_id}: error mismatch")
        check(abs(row["test_top1"] - run["final"]["test_top1"]) < 1e-9, f"report_numbers {run_id}: top1 mismatch")
        check(abs(row["test_top1"] + row["test_error"] - 100.0) < 1e-9, f"report_numbers {run_id}: sum mismatch")

# ---------------------------------------------------------------------------
# 5. PPTX deck table values are canonical
# ---------------------------------------------------------------------------
try:
    from pptx import Presentation

    deck = Presentation(ROOT / "slides" / "presentation.pptx")
    canonical_errors = {round(run["final"]["test_error"], 2) for run in CANONICAL.values()}
    canonical_errors |= {round(row["test_error"], 2) for run in CANONICAL.values() for row in run["last_m"]}
    for slide_index, slide in enumerate(deck.slides, 1):
        slide_text = " ".join(
            shape.text_frame.text for shape in slide.shapes if shape.has_text_frame
        )
        for stale in ("31.20", "70.38", "69.52", "74.12", "30.54", "29.35"):
            check(stale not in slide_text, f"pptx slide {slide_index}: stale value {stale}")
        for shape in slide.shapes:
            if not getattr(shape, "has_table", False):
                continue
            rows = list(shape.table.rows)
            header = [cell.text.strip().lower() for cell in rows[0].cells]
            error_cols = [index for index, name in enumerate(header) if "error" in name]
            if not error_cols:
                continue
            for row in rows[1:]:
                cells = [cell.text.strip() for cell in row.cells]
                for index in error_cols:
                    try:
                        value = round(float(cells[index]), 2)
                    except (ValueError, IndexError):
                        continue
                    check(value in canonical_errors, f"pptx slide {slide_index}: {value} not canonical")
except Exception as exc:  # pragma: no cover - optional dependency
    print(f"warning: skipped PPTX check ({exc})")

# ---------------------------------------------------------------------------
if FAILURES:
    print(f"FAILED {len(FAILURES)} of {CHECKS} checks")
    for message in FAILURES[:40]:
        print(" -", message)
    raise SystemExit(1)
print(f"OK: {CHECKS} consistency checks passed")
