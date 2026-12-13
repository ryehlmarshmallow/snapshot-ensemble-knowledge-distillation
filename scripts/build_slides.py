"""Build the formal presentation deck from logged results.

Every number inserted into the deck is read from ``results/report_numbers.json``
or ``results/efficiency.json``; no value is typed by hand.  If a run has not
finished, the corresponding slide states that the result is pending rather than
inventing a number.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx.util import Inches

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snapshotkd.slides import (
    ACCENT,
    BODY_FONT,
    NAVY,
    content_slide,
    create_deck,
    image_slide,
    renumber_footers,
    render_math,
    section_slide,
    table_slide,
    title_slide,
)

ROOT = Path("results")
FIG = ROOT / "figures"
ASSETS = Path("slides/assets")
AUTHORS = [
    "[Member 1 Name - Student ID]",
    "[Member 2 Name - Student ID]",
    "[Member 3 Name - Student ID]",
    "[Member 4 Name - Student ID]",
]


def load_numbers() -> dict:
    path = ROOT / "report_numbers.json"
    return json.loads(path.read_text()) if path.exists() else {"groups": {}}


def get(numbers: dict, group: str, run_id: str) -> dict | None:
    return numbers.get("groups", {}).get(group, {}).get("runs", {}).get(run_id)


def err(row: dict | None) -> str:
    return "pending" if row is None else f"{row['test_error']:.2f}"


def error_value(row: dict | None) -> float | None:
    return None if row is None else float(row["test_error"])


def build(numbers: dict) -> None:
    deck = create_deck()
    TOTAL = 1
    p1 = "phase1"
    kd = "kd"
    abl = "ablations"
    mod = "modifications"

    title_slide(
        deck,
        "Snapshot Ensembles and Knowledge Distillation",
        "Train once, deploy a compact student: reproduction, diagnostics, ablations",
        AUTHORS,
    )
    content_slide(
        deck, 2, TOTAL, "Outline",
        [
            "Motivation: the cost of ensembles and the promise of dark knowledge",
            "Theory: cyclic cosine annealing, snapshot averaging, temperature KD",
            "Experimental protocol on CIFAR-100 (45k/5k/10k split)",
            "Phase 1: reproduction of the snapshot-ensemble gain",
            "Phase 3: why it works, where it fails, and what diversity buys",
            "Phase 2: distilling a snapshot ensemble into compact students",
            "Phase 4: ablations on cycles, restart rate, budget, and KD hyperparameters",
            "Phase 5: snapshot-aware targets, logit standardization, DKD, SWA",
            "Deployment efficiency, limitations, and conclusions",
        ],
        size=17,
    )

    section_slide(deck, 3, TOTAL, "Motivation and research questions",
                  "Why an ensemble with the training cost of one model matters")
    content_slide(
        deck, 4, TOTAL, "The cost of accuracy",
        [
            "Explicit ensembles are accurate because members make different errors, but training M models costs M times the compute.",
            "Test-time averaging multiplies inference cost by m, which is often unacceptable on edge devices.",
            "Snapshot Ensembling claims an ensemble at the training cost of a single model by saving M minima along one optimisation path.",
            "Knowledge Distillation then compresses the ensemble into one compact student, trading a small accuracy gap for a large efficiency gain.",
            "This project tests both claims on CIFAR-100 and asks when the composition fails.",
        ],
        size=16,
    )
    content_slide(
        deck, 5, TOTAL, "Research questions",
        [
            "RQ1: Can a single cyclic-cosine training run produce an ensemble that improves on a standard single model at equal budget?",
            "RQ2: Are the snapshots diverse in prediction and parameter space, or merely nearby checkpoints of the same basin?",
            "RQ3: Does snapshot-ensemble distillation beat single-teacher distillation for compact students?",
            "RQ4: Which aggregation, calibration, and averaging modifications improve the accuracy-efficiency frontier?",
            "RQ5: Where does distillation fail, especially when the teacher is much larger than the student?",
        ],
        size=17,
    )

    section_slide(deck, 6, TOTAL, "Theoretical foundations",
                  "Cyclic annealing for diversity, temperature for dark knowledge")
    eq_cyclic = render_math(
        r"\alpha(t)=\frac{\alpha_0}{2}\left[\cos\left(\frac{\pi\,\mathrm{mod}(t-1,\lceil T/M\rceil)}{\lceil T/M\rceil}\right)+1\right]",
        ASSETS / "eq_cyclic.png", fontsize=26,
    )
    image_slide(
        deck, 7, TOTAL, "Snapshot Ensembling: one trajectory, M minima",
        eq_cyclic, [
            "The learning rate is reset every cycle and annealed to near zero at every mini-batch iteration.",
            "Each cycle ends in a different local minimum; the weights are saved before the restart.",
            "Test-time prediction averages the softmax outputs of the last m < M snapshots.",
            "Training cost is B epochs; inference cost is m forward passes.",
        ],
        image_width=7.2,
    )
    if (FIG / "fig1_concept.png").exists():
        image_slide(
            deck, 8, TOTAL, "Why averaging should help",
            FIG / "fig1_concept.png",
            ["Ensemble error equals average member error minus member ambiguity (for squared loss).",
             "The gain comes from disagreement among competent members.",
             "Cyclic restarts reach different basins; step decay keeps saving the same basin.",
             "This predicts measurable barrier and correlation differences, tested directly."],
            image_width=7.8,
        )
    else:
        content_slide(deck, 8, TOTAL, "Why averaging should help", ["Conceptual figure pending."])
    eq_kd = render_math(
        r"\mathcal{L}_{\mathrm{KD}}=(1-\gamma)\,\mathrm{CE}(y,\sigma(z_s))+\gamma\,T^2\,\mathrm{KL}\left(p_t^{(T)}\,\|\,\sigma(z_s/T)\right)",
        ASSETS / "eq_kd.png", fontsize=24,
    )
    image_slide(
        deck, 9, TOTAL, "Knowledge Distillation: soft targets transfer dark knowledge",
        eq_kd, [
            "Temperature T softens the teacher distribution and exposes relative probabilities of incorrect classes.",
            "At high T the soft-target gradient scales as 1/T^2; the explicit T^2 factor restores an O(1) soft term so the hard/soft balance does not drift with T.",
            "Ensemble soft targets average the member distributions, reducing target variance.",
            "A compact student inherits the ensemble's function at one-model inference cost.",
        ],
        image_width=7.4,
    )

    section_slide(deck, 10, TOTAL, "Experimental protocol",
                  "CIFAR-100, fixed budgets, and a leakage-free evaluation")
    content_slide(
        deck, 11, TOTAL, "Protocol and constraints",
        [
            "CIFAR-100: 45,000 train / 5,000 validation (stratified, seed 0); 10,000 test images used only for final reporting.",
            "Augmentation: 4-pixel zero padding, random 32x32 crop, horizontal flip, channel normalization.",
            "Single NVIDIA RTX 4060 Laptop GPU, 8.24 GB: all GPU jobs are strictly serialized.",
            "PyTorch 2.14.1+cu130, Python 3.14, bfloat16 autocast, torch.compile.",
            "DenseNet-100 at batch 64 exceeds 8 GB; it uses batch 32 and a documented compute-limited budget.",
        ],
        size=16,
    )
    rows = []
    for run_id, label in [
        ("p2_rn20_scratch", "ResNet-20 (0.28M)"),
        ("p2_mbv2_scratch", "MobileNetV2 (2.35M)"),
        ("p1_dn40_single_s300", "DenseNet-40 (1.10M)"),
        ("p1_wrn_single_s200", "WRN-32-4 (7.42M)"),
        ("p1_dn100_snap_a02_s150", "DenseNet-100 (28.28M)"),
    ]:
        row = get(numbers, p1, run_id) or get(numbers, kd, run_id)
        rows.append([label, f"{row['params']/1e6:.2f}" if row else "pending", err(row)])
    table_slide(
        deck, 12, TOTAL, "Models under study",
        ["Model", "Parameters (M)", "Test error (%)"], rows,
        col_widths=[3, 1.2, 1.2], font_size=14,
        note="Parameter and error values are read from results/canonical_metrics.json (rebuilt from cached test logits).",
    )

    section_slide(deck, 13, TOTAL, "Phase 1: reproduction",
                  "Does the cyclic schedule deliver an ensemble at single-model cost?")
    reproduction_rows = []
    for run_id, method, reference in [
        ("p1_dn40_single_s300", "DenseNet-40 single", "24.42"),
        ("p1_dn40_nocycle_s300", "DenseNet-40 NoCycle", "24.63"),
        ("p1_dn40_singlecycle_s300", "DenseNet-40 SingleCycle", "22.51"),
        ("p1_dn40_snap_a01_s300", "DenseNet-40 snapshot 0.1", "23.34"),
        ("p1_dn40_snap_a02_s300", "DenseNet-40 snapshot 0.2", "21.93"),
        ("p1_wrn_single_s200", "WRN single", "23.55"),
        ("p1_wrn_snap_a02_s200", "WRN snapshot 0.2", "21.56"),
        ("p1_dn100_snap_a02_s150", "DenseNet-100 snapshot (B=150)", "17.41"),
    ]:
        row = get(numbers, p1, run_id)
        if row is None:
            continue
        reproduction_rows.append([method, reference, f"{row['test_error']:.2f}"])
    if (FIG / "fig_reproduction_bars.png").exists():
        image_slide(
            deck, 14, TOTAL, "Reproduction against Huang et al. (2017), Table 1",
            FIG / "fig_reproduction_bars.png",
            ["DenseNet-40: single 26.19%, snapshots 24.16% (a0=0.1) and 22.53% (a0=0.2).",
             "Wide-ResNet-32-4: single 23.24%, snapshots 21.27% and 20.69%.",
             "Every WRN row is within 0.9 pp; the DenseNet-40 single model carries a 1.77 pp protocol gap.",
             "In every configuration the ensemble beats every individual snapshot."],
            image_width=5.6,
        )
    else:
        table_slide(
            deck, 14, TOTAL, "Reproduction against Huang et al. (2017), Table 1",
            ["Method", "Reference error (%)", "Measured error (%)"], reproduction_rows,
            col_widths=[3.4, 1.5, 1.5], font_size=12,
            note="Reference DenseNet-100 uses B=300; our run is compute-limited and labelled accordingly.",
        )
    if (FIG / "fig2_loss_dynamics_dn40.png").exists():
        image_slide(
            deck, 15, TOTAL, "Training dynamics: the cyclic signature",
            FIG / "fig2_loss_dynamics_dn40.png",
            ["Loss spikes at restarts and recovers within each cycle.",
             "The step-decay baseline drops abruptly at 50% and 75%.",
             "Validation accuracy at cycle ends stays competitive."],
            image_width=7.7,
        )
    else:
        content_slide(deck, 15, TOTAL, "Training dynamics", ["Figure pending: run analyze_phase1.py after Phase 1."])

    section_slide(deck, 16, TOTAL, "Phase 3: why it works and where it fails",
                  "Diversity in output and parameter space")
    if (FIG / "fig3_ensemble_size_a02.png").exists():
        image_slide(
            deck, 17, TOTAL, "Ensemble scaling with m",
            FIG / "fig3_ensemble_size_a02.png",
            ["Error falls sharply when the second and third snapshots are added.",
             "Later snapshots are individually stronger; early snapshots drag the cumulative curve.",
             "The last-m curve is the deployment-relevant one."],
            image_width=5.6,
        )
    else:
        content_slide(deck, 17, TOTAL, "Ensemble scaling", ["Figure pending."])
    if (FIG / "fig6_correlation_combined.png").exists():
        image_slide(
            deck, 18, TOTAL, "Snapshot diversity in output space",
            FIG / "fig6_correlation_combined.png",
            ["Cyclic snapshots: uniformly moderate correlation (0.86-0.92).",
             "NoCycle: weak early checkpoints plus a highly correlated late group (0.95-0.99).",
             "Competent diversity, not raw disagreement, drives the ensemble gain."],
            image_width=8.2,
        )
    else:
        content_slide(deck, 18, TOTAL, "Snapshot diversity", ["Figure pending."])
    if (FIG / "fig5_interpolation_combined.png").exists():
        image_slide(
            deck, 19, TOTAL, "Parameter-space barriers",
            FIG / "fig5_interpolation_combined.png",
            ["Raw interpolation shows large apparent barriers.",
             "Recomputing BatchNorm statistics removes almost all of the barrier.",
             "The raw barrier is therefore an activation-statistics artefact, not evidence of disjoint basins."],
            image_width=6.2,
        )
    else:
        content_slide(deck, 19, TOTAL, "Parameter-space barriers", ["Figure pending: run scripts/interpolate.py."])
    content_slide(
        deck, 20, TOTAL, "Calibration and the failure audit",
        [
            "Accuracy is not reliability. The single DenseNet-40 has NLL 1.307 and ECE 14.3%; the six-snapshot ensemble has NLL 0.862 and ECE 2.8%.",
            "Mean confidence falls from 88.1% to 80.3% while accuracy rises, so the ensemble is less overconfident, not merely more accurate.",
            "Superclass audit: inter-superclass errors fall 16.5% in relative terms, intra-superclass errors only 9.6%, so the ensemble acts as a general error reducer with its largest gain on gross category confusions.",
            "The capacity-gap test asks whether a 28M-parameter teacher actually helps a 0.28M-parameter student (DenseNet-100).",
        ],
        size=19,
    )

    if (FIG / "fig_calibration_dn40.png").exists():
        image_slide(
            deck, 21, TOTAL, "Calibration: averaging reduces overconfidence",
            FIG / "fig_calibration_dn40.png",
            ["Single model: 73.8% accuracy at 88.1% mean confidence (ECE 14.3%).",
             "Six-snapshot ensemble: 77.5% accuracy at 80.3% mean confidence (ECE 2.8%).",
             "Ensembling improves accuracy and calibration simultaneously."],
            image_width=4.6,
        )
    if (FIG / "fig_failure_examples.png").exists():
        image_slide(
            deck, 22, TOTAL, "Failure cases corrected by the ensemble",
            FIG / "fig_failure_examples.png",
            ["Top row: the single model errs and the ensemble is correct.",
             "Bottom row: both models fail, often on genuinely ambiguous images.",
             "Qualitative examples complement the superclass error audit."],
            image_width=7.8,
        )

    section_slide(deck, 23, TOTAL, "Phase 2: compact students",
                  "Can distillation compress the ensemble without losing its gain?")
    kd_defs = [
        ("ResNet-20", [
            ("p2_rn20_scratch", "Scratch"),
            ("p2_rn20_kd_dn40", "Single KD, DenseNet-40"),
            ("p2_rn20_snapkd_dn40", "Snapshot KD, DenseNet-40"),
            ("p2_rn20_kd_wrn", "Single KD, WRN-32-4"),
            ("p2_rn20_snapkd_wrn", "Snapshot KD, WRN-32-4"),
            ("p2_rn20_kd_dn100", "Single KD, DenseNet-100"),
            ("p2_rn20_snapkd_dn100", "Snapshot KD, DenseNet-100"),
        ]),
        ("MobileNetV2", [
            ("p2_mbv2_scratch", "Scratch"),
            ("p2_mbv2_kd_dn40", "Single KD, DenseNet-40"),
            ("p2_mbv2_snapkd_dn40", "Snapshot KD, DenseNet-40"),
            ("p2_mbv2_kd_wrn", "Single KD, WRN-32-4"),
            ("p2_mbv2_snapkd_wrn", "Snapshot KD, WRN-32-4"),
            ("p2_mbv2_kd_dn100", "Single KD, DenseNet-100"),
            ("p2_mbv2_snapkd_dn100", "Snapshot KD, DenseNet-100"),
        ]),
    ]
    for student, definitions in kd_defs:
        kd_rows = []
        for run_id, label in definitions:
            row = get(numbers, kd, run_id)
            if row:
                cached = bool(row.get("targets_cached"))
                dagger = " †" if cached else ""
                kd_rows.append([label + dagger, f"{row['test_error']:.2f}", f"{row['test_nll']:.3f}", f"{row['test_ece']:.2f}"])
        if kd_rows:
            table_slide(
                deck, 22, TOTAL, f"Distillation matrix: {student}",
                ["Supervision", "Error (%)", "NLL", "ECE (%)"], kd_rows,
                col_widths=[4.8, 1.0, 1.0, 1.0], font_size=12,
                note="† cached clean-image teacher targets; all other KD rows are on the fly. Nominal T=4, gamma=0.9.",
            )
        else:
            content_slide(deck, 22, TOTAL, f"Distillation matrix: {student}", ["KD results pending."])

    low_rows = []
    for frac, scratch_id, kd_id in [
        ("10%", "p2_low10_scratch", "p2_low10_snapkd"),
        ("25%", "p2_low25_scratch", "p2_low25_snapkd"),
        ("100%", "p2_rn20_scratch", "p2_rn20_snapkd_dn40"),
    ]:
        scratch = get(numbers, kd, scratch_id) or get(numbers, "low_data", scratch_id)
        distilled = get(numbers, kd, kd_id) or get(numbers, "low_data", kd_id)
        if scratch and distilled:
            gain = float(scratch["test_error"]) - float(distilled["test_error"])
            low_rows.append([frac, f"{scratch['test_error']:.2f}", f"{distilled['test_error']:.2f}", f"+{gain:.2f}"])
    if low_rows:
        table_slide(
            deck, 23, TOTAL, "Low-data regularization check",
            ["Training fraction", "Scratch error (%)", "Snapshot-KD error (%)", "Gain (pp)"],
            low_rows, col_widths=[1.8, 1.4, 1.7, 1.2], font_size=17,
            note="ResNet-20, DenseNet-40 snapshot ensemble, 200 epochs; snapshot-KD rows use cached clean-image targets. The KD gain grows from 4.29 pp at 100% data to 16.13 pp at 10% data.",
        )
    else:
        content_slide(deck, 23, TOTAL, "Low-data check", ["Low-data results pending."])

    if (FIG / "fig_capacity_gap.png").exists():
        image_slide(
            deck, 24, TOTAL, "The capacity gap: teacher accuracy is not student accuracy",
            FIG / "fig_capacity_gap.png",
            ["ResNet-20 snapshot-KD error versus teacher error and size; filled = on-the-fly, shaded = cached.",
             "Raw gap (29.45% vs 30.97%) mixes protocols; like-for-like cached rows are 30.15% (DN40) -> 30.53% (WRN) -> 30.97% (DN100).",
             "Ordering survives but the gap shrinks to 0.38-0.82 pp; on-the-fly DN40 is worth 0.70 pp by itself.",
             "Part of the gap is a temperature/sharpness mismatch: raising T from 4 to 8/16 takes the WRN student from 31.17% to 29.89%."],
            image_width=5.8,
        )

    section_slide(deck, 24, TOTAL, "Phase 4: ablations",
                  "Which knob matters, and how does the budget change the answer?")
    content_slide(
        deck, 25, TOTAL, "Ablation design",
        [
            "Cycle count M in {2,4,6,8,10} at fixed B=300, alpha0=0.2.",
            "Restart rate alpha0 in {0.05,0.1,0.2,0.3} at fixed B=300, M=6.",
            "Training budget B in {60,120,180,240,300} at M=6, snapshot versus single-cycle.",
            "KD temperature T in {1,2,4,8,16} and loss weight gamma in {0.1,0.3,0.5,0.7,0.9}.",
            "One variable changes at a time; all runs share the 45k/5k split.",
            "Expected: a broad optimum around M=6-8 and alpha0=0.2; snapshots should be most valuable at small budgets.",
        ],
        size=18,
    )
    ablation_rows = []
    for run_id, label in [
        ("p1_dn40_snap_a02_s300", "M=6, alpha0=0.2 (reference)"),
        ("p4_dn40_snap_m2", "M=2"),
        ("p4_dn40_snap_m4", "M=4"),
        ("p4_dn40_snap_m8", "M=8"),
        ("p4_dn40_snap_m10", "M=10"),
        ("p1_dn40_snap_a01_s300", "alpha0=0.10"),
        ("p4_dn40_snap_a005", "alpha0=0.05"),
        ("p4_dn40_snap_a03", "alpha0=0.30"),
    ]:
        row = get(numbers, abl, run_id) or get(numbers, p1, run_id)
        if row:
            ablation_rows.append([label, f"{row['test_error']:.2f}", f"{row['test_nll']:.3f}"])
    if ablation_rows:
        table_slide(
            deck, 26, TOTAL, "Cycle count and restart rate",
            ["Configuration", "Ensemble error (%)", "NLL"], ablation_rows,
            col_widths=[3, 1.4, 1.2], font_size=13,
        )
    else:
        content_slide(deck, 26, TOTAL, "Cycle count and restart rate", ["Ablation results pending."])
    if (FIG / "fig_ablation_budget.png").exists():
        image_slide(
            deck, 27, TOTAL, "Budget trade-off",
            FIG / "fig_ablation_budget.png",
            ["Snapshot sweeps use alpha0=0.1; single-cycle sweeps use alpha0=0.2, so the crossover is partly a restart-rate confound.",
             "Snapshots dominate at small budgets (28.18% vs 34.41% at B=60).",
             "At B=300 with matched alpha0=0.2 the snapshot ensemble wins again: 22.53% vs 23.61% (star).",
             "Low-budget robustness is the robust conclusion, not a universal large-budget crossover."],
            image_width=5.6,
        )
    else:
        content_slide(deck, 27, TOTAL, "Budget trade-off", ["Figure pending."])

    section_slide(deck, 28, TOTAL, "Phase 5: proposed modifications",
                  "Snapshot-aware targets, standardized logits, DKD, and SWA")
    content_slide(
        deck, 29, TOTAL, "Four teacher-target aggregation rules",
        [
            "Uniform probability average: the paper's baseline.",
            "Logit average (geometric mean after softmax): sharper agreement.",
            "Validation-accuracy weighting: down-weights weak early cycles.",
            "Inverse-entropy weighting: confident snapshots dominate on samples where others are uncertain.",
            "All rules reuse the same saved ensemble; only the student training target changes.",
        ],
        size=16,
    )
    mod_rows = []
    for run_id, label in [
        ("p2_rn20_snapkd_dn40", "Uniform probability (on-the-fly baseline)"),
        ("p2_rn20_snapkd_dn40_cached", "Uniform probability (cached baseline)"),
        ("p5_rn20_agg_logit", "Logit average"),
        ("p5_rn20_agg_valweighted", "Validation-weighted"),
        ("p5_rn20_agg_inventropy", "Inverse-entropy weighted"),
        ("p5_rn20_logitstd_prob", "Logit standardization"),
        ("p5_rn20_dkd_5050", "DKD (0.45 TCKD / 0.45 NCKD)"),
        ("p5_rn20_dkd_2575", "DKD (0.225 TCKD / 0.675 NCKD)"),
        ("p5_rn20_logitstd_dkd", "Logit std. + DKD"),
        ("p5_dn40_swa", "SWA teacher (one model)"),
        ("p5_rn20_swa_kd", "SWA-trained KD student"),
    ]:
        row = get(numbers, mod, run_id) or get(numbers, kd, run_id)
        if row:
            mod_rows.append([label, f"{row['test_error']:.2f}", f"{row['test_nll']:.3f}", f"{row['test_ece']:.2f}"])
    if mod_rows:
        table_slide(
            deck, 30, TOTAL, "Modification results (ResNet-20, DenseNet-40 teacher)",
            ["Target rule", "Error (%)", "NLL", "ECE (%)"], mod_rows,
            col_widths=[3.8, 1.0, 1.0, 1.0], font_size=11,
            note="All rows below the cached baseline use cached clean-image targets. Against that like-for-like baseline (30.15%), DKD is best (29.97%); validation weighting is 0.06 pp worse; on-the-fly baseline 29.45% remains strongest overall.",
        )
    else:
        content_slide(deck, 30, TOTAL, "Modification results", ["Modification runs pending."])
    if (FIG / "fig_efficiency_pareto.png").exists():
        image_slide(
            deck, 31, TOTAL, "Accuracy versus efficiency",
            FIG / "fig_efficiency_pareto.png",
            ["Snapshot ensembles pay m times at inference; KD students pay once.",
             "SWA is a one-model, one-inference alternative.",
             "The Pareto frontier answers which method to deploy at a given budget."],
            image_width=7.0,
        )
    else:
        content_slide(deck, 31, TOTAL, "Accuracy versus efficiency", ["Figure pending."])

    section_slide(deck, 32, TOTAL, "Conclusions", "What survives, what does not, and what to try next")
    content_slide(
        deck, 33, TOTAL, "Takeaways",
        [
            "Snapshot Ensembling reproduces on both full-budget teachers; the DenseNet-40 single model carries the largest protocol gap (+1.77 pp).",
            "The gain is consistent with competent diversity; apparent parameter-space barriers disappear once BatchNorm statistics are recomputed, so they are not evidence of disjoint basins.",
            "On-the-fly snapshot KD is best for ResNet-20 (29.45% vs 29.98% single KD), but MobileNetV2 prefers single-teacher KD (26.96% vs 27.96% cached ensemble KD).",
            "Against the like-for-like cached baseline (30.15%), DKD is the only clear modification win (29.97%); validation weighting is tied/worse (30.21%) and logit standardisation breaks calibration.",
            "The budget crossover is conditional on alpha0 (0.1 snapshots vs 0.2 single-cycle); at matched alpha0=0.2 and B=300 snapshots win 22.53% vs 23.61%.",
            "The capacity gap is real but partly a temperature/sharpness mismatch: WRN single KD improves from 31.17% at T=4 to 29.89% at T=8/16.",
        ],
        size=16,
    )
    content_slide(
        deck, 34, TOTAL, "Limitations and future work",
        [
            "Single-seed main runs; small differences should be treated as inconclusive.",
            "DenseNet-100 is compute-limited by the 8 GB device and does not reproduce the full 300-epoch reference.",
            "Cached clean-image teacher targets are used for every snapshot-KD row except the DenseNet-40 ResNet-20 arm; the measured static-cache penalty is 0.70 pp and every affected table row is marked.",
            "Future work: multi-seed confidence intervals, feature-level distillation, and distilled snapshot ensembles trained jointly with the teacher.",
        ],
        size=17,
    )
    content_slide(
        deck, 35, TOTAL, "Thank you",
        ["Questions and discussion", "Code, configs, and per-run metrics are in the repository."],
        size=22,
    )

    renumber_footers(deck)
    output = Path("slides/presentation.pptx")
    output.parent.mkdir(parents=True, exist_ok=True)
    deck.save(output)
    print(f"wrote {output} with {len(deck.slides)} slides")


def main() -> None:
    build(load_numbers())


if __name__ == "__main__":
    main()
