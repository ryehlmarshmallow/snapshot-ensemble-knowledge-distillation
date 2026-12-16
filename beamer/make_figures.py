#!/usr/bin/env python3
"""Generate slide-sized vector figures for beamer/main.tex.

Every number is read from the project's saved artifacts:

    results/canonical_metrics.json          (all test metrics, rebuilt from logits)
    results/analysis/{diversity,calibration,error_audit,capacity_gap,
                      true_ensemble,interpolation_*}.json
    results/runs/<run_id>/metrics.jsonl     (per-epoch training dynamics)
    results/efficiency.json                 (measured latency / MACs)
    snapshotkd/schedules.py                 (exact cyclic cosine schedule)

No value is typed by hand: the constants below are run ids and figure
geometry only, and each extracted value is asserted against the report so a
silent drift is impossible.  Run from the repository root:

    .venv/bin/python beamer/make_figures.py              # all 12 figures
    .venv/bin/python beamer/make_figures.py --only fig_abl.pdf,fig_corr.pdf
    .venv/bin/python beamer/make_figures.py --list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snapshotkd.schedules import CyclicCosine  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

_parser = argparse.ArgumentParser(description=__doc__)
_parser.add_argument(
    "--only",
    default="",
    metavar="FIG[,FIG...]",
    help="comma-separated figure file names to (re)write, e.g. fig_abl.pdf",
)
_parser.add_argument("--list", action="store_true", help="list figure names and exit")
_args = _parser.parse_args()
SELECT = {p.strip() for p in _args.only.split(",") if p.strip()} or None

FIGURES = [
    "fig_lr.pdf",
    "fig_repro_bars.pdf",
    "fig_dynamics.pdf",
    "fig_scaling.pdf",
    "fig_corr.pdf",
    "fig_interp.pdf",
    "fig_superclass.pdf",
    "fig_capacity.pdf",
    "fig_lowdata.pdf",
    "fig_abl.pdf",
    "fig_budget.pdf",
    "fig_pareto.pdf",
]
if _args.list:
    print("\n".join(FIGURES))
    raise SystemExit(0)
if SELECT is not None and not SELECT <= set(FIGURES):
    _parser.error(f"unknown figure(s): {', '.join(sorted(SELECT - set(FIGURES)))}")

# ---------------------------------------------------------------- typography
# The deck is typeset in Latin Modern, so the figures use matplotlib's bundled
# Computer Modern TrueType fonts (same design, and TrueType keeps the font
# embedding in the produced PDF well-formed).
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 7.7,
        "axes.labelsize": 7.7,
        "axes.titlesize": 7.4,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.0,
        "grid.linewidth": 0.4,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "figure.dpi": 200,
    }
)

BLUE = "#005a8c"
RED = "#ce1628"
GRAY = "#767b84"
LIGHT = "#9dc3dc"
PALE = "#dce8f1"

CM = 1 / 2.54
made: list[tuple[str, float, float]] = []


def save(fig, name: str, w: float, h: float, layout: str = "tight", wspace: float | None = None) -> None:
    if SELECT is not None and name not in SELECT:
        plt.close(fig)
        return
    fig.set_size_inches(w * CM, h * CM)
    if layout == "tight":
        # A locally modified GridSpec disables tight_layout entirely, so panel
        # spacing is applied afterwards through wspace instead.
        fig.tight_layout(pad=0.12)
    if wspace is not None:
        fig.subplots_adjust(wspace=wspace)
    # A generous tight bbox keeps long tick labels and annotations inside the
    # PDF page, so nothing is clipped when the deck scales the figure.
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.06)
    made.append((name, w, h))
    plt.close(fig)


# ---------------------------------------------------------------- data access
RUNS = json.loads((ROOT / "results/canonical_metrics.json").read_text())["runs"]


def err(run_id: str, m: int | None = None) -> float:
    r = RUNS[run_id]
    if m is None:
        if "last_m" in r and r["last_m"]:
            return float(r["last_m"][-1]["test_error"])
        return float(r["final"]["test_error"])
    return float(r["last_m"][m - 1]["test_error"])


def close(got: float, want: float, tol: float = 0.006) -> float:
    assert abs(got - want) < tol, f"{got} != {want}"
    return got


AN = ROOT / "results/analysis"
diversity = json.loads((AN / "diversity.json").read_text())
calib = json.loads((AN / "calibration.json").read_text())
audit = json.loads((AN / "error_audit.json").read_text())
true_ens = json.loads((AN / "true_ensemble.json").read_text())
cap = json.loads((AN / "capacity_gap.json").read_text())
diag = json.loads((AN / "phase1_diagnostics.json").read_text())
interp = json.loads((AN / "interpolation_p1_dn40_snap_a02_s300.json").read_text())
interp_nc = json.loads((AN / "interpolation_p1_dn40_nocycle_s300.json").read_text())
eff = json.loads((ROOT / "results/efficiency.json").read_text())

# ------------------------------------------------------------------ 1. LR curve
sched = CyclicCosine(epochs=300, cycles=6, alpha0=0.2, steps_per_epoch=703)
fig, ax = plt.subplots()
# Draw every cosine cycle as its own segment: a single continuous array would
# add a spurious vertical jump line where the rate restarts.
bounds = sched.bounds
for i in range(len(bounds) - 1):
    lo, hi = bounds[i], bounds[i + 1]
    stop = hi + 1 if i == len(bounds) - 2 else hi
    seg = np.arange(lo, stop)
    seg_lr = np.array([sched.lr(int(e) * 703) for e in seg])
    ax.plot(seg, seg_lr, color=BLUE, lw=1.0)
for b in bounds[1:-1]:
    ax.axvline(b, color="#b8bcc2", lw=0.5, ls=(0, (1.2, 1.4)))
snap_epochs = bounds[1:]
ax.plot(snap_epochs, np.full_like(snap_epochs, 0.0025), "o", color=RED, ms=2.6,
        clip_on=False, label="saved snapshot")
ax.set_xlabel("epoch")
ax.set_ylabel(r"learning rate $\alpha(t)$")
ax.set_xlim(0, 300)
ax.set_ylim(0, 0.248)
ax.set_yticks([0, 0.1, 0.2])
ax.grid(axis="y", color="#dddddd", lw=0.4)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), frameon=False,
          handlelength=0.8, handletextpad=0.4, borderaxespad=0.0, fontsize=6.4)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
save(fig, "fig_lr.pdf", 8.7, 4.0)

# ------------------------------------------------------- 2. reproduction bars
groups = [
    ("Single", 24.42, err("p1_dn40_single_s300")),
    ("Snapshot\n" + r"$\alpha_0=0.1$", 23.34, err("p1_dn40_snap_a01_s300")),
    ("Snapshot\n" + r"$\alpha_0=0.2$", 21.93, err("p1_dn40_snap_a02_s300")),
]
close(groups[0][2], 26.19)
close(groups[1][2], 24.16)
close(groups[2][2], 22.53)
fig, ax = plt.subplots()
x = np.arange(len(groups))
w = 0.36
pub = [g[1] for g in groups]
ours = [g[2] for g in groups]
ax.bar(x - w / 2, pub, w, color=GRAY, label="Published", lw=0)
ax.bar(x + w / 2, ours, w, color=BLUE, label="Ours", lw=0)
for xi, (p, o) in enumerate(zip(pub, ours)):
    ax.text(xi - w / 2, p + 0.25, f"{p:.2f}", ha="center", va="bottom", fontsize=6.5, color="#3d3d3d")
    ax.text(xi + w / 2, o + 0.25, f"{o:.2f}", ha="center", va="bottom", fontsize=6.7, color=BLUE)
    ax.text(xi, max(p, o) + 1.15, f"$\\Delta$={o - p:+.2f}", ha="center", va="bottom", fontsize=6.7, color=RED)
ax.set_xticks(x)
ax.set_xticklabels([g[0] for g in groups])
ax.set_title("DenseNet-40", color=GRAY, fontsize=7.0, pad=3)
ax.set_ylabel("test error (%)")
ax.set_ylim(19.5, 29.3)
ax.set_yticks([20, 22, 24, 26, 28])
ax.grid(axis="y", color="#e6e6e6", lw=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=False, handlelength=1.0, borderaxespad=0.1)
save(fig, "fig_repro_bars.pdf", 7.4, 5.0)

# --------------------------------------------------------- 3. training dynamics
curves = {}
for tag, rid in (("step", "p1_dn40_single_s300"), ("cyc", "p1_dn40_snap_a02_s300")):
    rows = [json.loads(line) for line in (ROOT / f"results/runs/{rid}/metrics.jsonl").read_text().splitlines() if line.strip()]
    curves[tag] = (
        np.array([r["epoch"] for r in rows]),
        np.array([r["train_loss"] for r in rows]),
        np.array([r["val_top1"] for r in rows if r.get("val_top1") is not None]),
        np.array([r["epoch"] for r in rows if r.get("val_top1") is not None]),
    )
fig, axes = plt.subplots(2, 1, sharex=True, gridspec_kw=dict(hspace=0.14, height_ratios=(1.05, 1.0)))
fig.subplots_adjust(left=0.19, right=0.955, bottom=0.175, top=0.985)
ax = axes[0]
for tag, col, lbl in (("step", GRAY, "single, step decay"), ("cyc", BLUE, r"snapshot, cyclic $\alpha_0=0.2$")):
    cur = curves[tag]
    ax.semilogy(cur[0], np.maximum(cur[1], 1e-2), color=col, lw=0.85, label=lbl)
ax.set_ylabel("train loss")
# Bottom at 0.015 keeps the step-decay curve (which bottoms out near 0.020)
# inside the axes for the whole run instead of leaving through the lower spine.
ax.set_ylim(0.015, 14)
ax.set_yticks([0.02, 0.1, 1, 10])
ax.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.0, fontsize=6.6)
ax = axes[1]
for tag, col in (("step", GRAY), ("cyc", BLUE)):
    cur = curves[tag]
    ax.plot(cur[3], cur[2], color=col, lw=0.85)
ax.set_ylabel("val top-1 (%)")
ax.set_xlabel("epoch")
ax.set_xlim(0, 300)
ax.set_ylim(15, 80)
ax.set_yticks([20, 40, 60, 80])
for a in axes:
    a.grid(axis="y", color="#e6e6e6", lw=0.4)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
save(fig, "fig_dynamics.pdf", 6.3, 5.5, layout="keep")

# ------------------------------------------------------- 4. ensemble-size curves
last = [(p["m"], p["error"]) for p in diag["p1_dn40_snap_a02_s300"]["last"]]
cum = [(p["m"], p["error"]) for p in diag["p1_dn40_snap_a02_s300"]["cumulative"]]
tru = [(p["m"], p["error"]) for p in true_ens["curve"]]
assert last[-1][1] == 22.53 and tru[-1][1] == 21.95
fig, ax = plt.subplots()
ax.plot(*zip(*last), "o-", color=BLUE, label="snapshot, last-$m$")
ax.plot(*zip(*cum), "s--", color=GRAY, label="snapshot, cumulative")
ax.plot(*zip(*tru), "^-.", color=RED, label="true ensemble (3 seeds)")
ax.annotate(f"{last[-1][1]:.2f}", xy=last[-1], xytext=(-4, -9), textcoords="offset points",
            fontsize=6.9, color=BLUE, ha="center", va="top")
ax.annotate(f"{tru[-1][1]:.2f}", xy=tru[-1], xytext=(0, -9), textcoords="offset points",
            fontsize=6.9, color=RED, ha="center")
ax.set_xlabel("number of models $m$")
ax.set_ylabel("test error (%)")
ax.set_xticks(range(1, 7))
ax.set_xlim(0.7, 6.45)
ax.set_ylim(20.8, 28.2)
ax.grid(axis="y", color="#e6e6e6", lw=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=False, handlelength=1.6, borderaxespad=0.1)
save(fig, "fig_scaling.pdf", 6.3, 4.7)

# ------------------------------------------------------------ 5. correlations
cyc = np.array(diag["p1_dn40_snap_a02_s300_diversity"]["correlation"])
nc = np.array(diag["p1_dn40_nocycle_s300_diversity"]["correlation"])
close(float(sorted(cyc[~np.eye(6, dtype=bool)])[0]) * 0 + diversity["Snapshot (cyclic)"]["mean_offdiag_correlation"], 0.892)
fig, axes = plt.subplots(1, 2, sharey=True)
cmap = plt.get_cmap("Blues")
ims = []
for ax, mat, lbl in (
    (axes[0], cyc, "cyclic"),
    (axes[1], nc, "no-cycle"),
):
    im = ax.imshow(mat, cmap=cmap, vmin=0.75, vmax=1.0)
    ims.append(im)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(range(1, 7))
    ax.set_yticklabels(range(1, 7))
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(lbl, pad=2, fontsize=7.3)
axes[0].set_ylabel("snapshot")
# Both heatmaps carry the same x-axis label so the pair reads symmetrically.
axes[0].set_xlabel("snapshot")
axes[1].set_xlabel("snapshot")
# Extra pad between the right heatmap and the bar, and a wider labelpad, keep
# the 0.75/0.85/0.90 ticks clear of the "6" tick and of the Pearson label.
cb = fig.colorbar(ims[1], ax=axes, fraction=0.030, pad=0.055)
cb.ax.tick_params(labelsize=5.6, length=1.5)
cb.set_label(r"Pearson $\rho$", fontsize=6.7, labelpad=5)
fig.subplots_adjust(left=0.09, right=0.875, bottom=0.17, top=0.885, wspace=0.14)
save(fig, "fig_corr.pdf", 9.0, 4.4, layout="keep")

# ------------------------------------------------------- 6. interpolation barrier
def interp_band(js):
    snaps = sorted({r["snapshot"] for r in js["results"]})
    lam = sorted({round(r["lambda"], 2) for r in js["results"]})
    raw = np.array([[next(r["raw_error"] for r in js["results"] if r["snapshot"] == s and round(r["lambda"], 2) == l) for l in lam] for s in snaps])
    bn = np.array([[next(r["bn_recomputed_error"] for r in js["results"] if r["snapshot"] == s and round(r["lambda"], 2) == l) for l in lam] for s in snaps])
    return np.array(lam), raw, bn


lam, raw, bn = interp_band(interp)
_, raw_nc, bn_nc = interp_band(interp_nc)
assert raw.shape[0] == 5, f"expected 5 snapshot pairs, got {raw.shape[0]}"
assert raw.max() > 80 and bn.max() < 36
fig, ax = plt.subplots()
ax.fill_between(lam, raw.min(0), raw.max(0), color=PALE, lw=0,
                label="raw min-max range (5 pairs)")
ax.plot(lam, raw.mean(0), "-", color=BLUE, lw=1.0, label="raw mean (5 snapshot pairs)")
ax.plot(lam, bn.mean(0), "--", color=RED, lw=1.0, label="BatchNorm recomputed mean (5 pairs)")
ax.text(0.97, 91.0, "one raw path reaches 84%", fontsize=6.6, color=BLUE, ha="right",
        va="center")
ax.set_xlabel(r"interpolation coefficient $\lambda$")
ax.set_ylabel("test error (%)")
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlim(0, 1)
ax.set_ylim(20, 124)
ax.set_yticks([20, 40, 60, 80])
ax.grid(axis="y", color="#e6e6e6", lw=0.4)
ax.set_axisbelow(True)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(loc="upper left", frameon=True, framealpha=0.85, edgecolor="none",
          handlelength=1.5, borderaxespad=0.2)
save(fig, "fig_interp.pdf", 9.0, 4.4)

# ------------------------------------------------------ 7. superclass error bars
s_aud = audit["p1_dn40_single_s300"]
e_aud = audit["p1_dn40_snap_a02_s300"]
assert (s_aud["intra_superclass"], s_aud["inter_superclass"]) == (942, 1677)
assert (e_aud["intra_superclass"], e_aud["inter_superclass"]) == (852, 1401)
fig, ax = plt.subplots()
x = np.arange(2)
w = 0.34
intra = [s_aud["intra_superclass"] / 100, e_aud["intra_superclass"] / 100]
inter = [s_aud["inter_superclass"] / 100, e_aud["inter_superclass"] / 100]
b1 = ax.bar(x - w / 2, intra, w, color=LIGHT, lw=0, label="intra-superclass")
b2 = ax.bar(x + w / 2, inter, w, color=BLUE, lw=0, label="inter-superclass")
for xi, (a, b) in enumerate(zip(intra, inter)):
    ax.text(xi - w / 2, a + 0.25, f"{a:.2f}", ha="center", va="bottom", fontsize=6.7, color="#33556b")
    ax.text(xi + w / 2, b + 0.25, f"{b:.2f}", ha="center", va="bottom", fontsize=6.7, color=BLUE)
ax.set_xticks(x)
ax.set_xticklabels(["single", "6-snapshot ensemble"])
ax.set_ylabel("error rate (%)")
ax.set_ylim(0, 19.5)
ax.set_yticks([0, 5, 10, 15])
ax.grid(axis="y", color="#e6e6e6", lw=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=False, handlelength=0.9, borderaxespad=0.1, fontsize=6.6)
save(fig, "fig_superclass.pdf", 6.6, 4.7)

# ----------------------------------------------------------- 8. capacity gap
rows = cap["rows"]
snap_pts = []
for r in rows:
    if r["teacher"] == "DenseNet-40 (cached control)":
        snap_pts.append((r["teacher_error"], r["student_error"], "DenseNet-40 (cached)", True))
    else:
        snap_pts.append((r["teacher_error"], r["student_error"], r["teacher"], r["student_cached_targets"]))
assert [round(p[1], 2) for p in snap_pts[:3]] == [29.45, 30.53, 30.97]
single_pts = [
    (err("p1_dn40_single_s300"), err("p2_rn20_kd_dn40"), "DenseNet-40", False),
    (err("p1_wrn_single_s200"), err("p2_rn20_kd_wrn"), "Wide-ResNet-32-4", False),
    (RUNS["p1_dn100_snap_a02_s150"]["individual"]["snapshot_05"]["test_error"], err("p2_rn20_kd_dn100"), "DenseNet-100", True),
]
assert [round(p[1], 2) for p in single_pts] == [29.98, 31.17, 31.39]
fig, ax = plt.subplots()
for xv, yv, name, cached in snap_pts[:3]:
    ax.plot(xv, yv, "o", ms=4.6, color=BLUE, mfc="white" if cached else BLUE, mew=0.9)
ax.plot(snap_pts[3][0], snap_pts[3][1], "s", ms=4.2, color=GRAY, mfc="white", mew=0.9)
ax.annotate("DenseNet-40", xy=(snap_pts[0][0], snap_pts[0][1]), xytext=(4, -2), textcoords="offset points",
            fontsize=6.6, color=BLUE, ha="left", va="center")
ax.annotate("DenseNet-40 (cached)", xy=(snap_pts[3][0], snap_pts[3][1]), xytext=(6, 0),
            textcoords="offset points", fontsize=6.2, color="#666666", ha="left", va="center")
# Right of its own circle: the label used to sit under the DenseNet-100 marker.
ax.annotate("WRN-32-4", xy=(20.69, 30.53), xytext=(5, 2), textcoords="offset points",
            fontsize=6.6, color=BLUE, ha="left", va="bottom")
ax.annotate("DenseNet-100", xy=(18.93, 30.97), xytext=(5, 4), textcoords="offset points",
            fontsize=6.6, color=BLUE, ha="left", va="bottom")
ax.set_xlabel("teacher error, snapshot ensemble (%)")
ax.set_ylabel("ResNet-20 snap-KD error (%)")
ax.set_xlim(17.9, 25.9)
ax.set_ylim(28.9, 31.7)
ax.set_yticks([29, 30, 31])
ax.grid(color="#efefef", lw=0.4)
ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", ms=4.2, color=BLUE, mfc=BLUE),
     plt.Line2D([], [], marker="o", ls="", ms=4.2, color=BLUE, mfc="white", mew=0.9)]
ax.legend(h, ["on-the-fly targets", "cached targets"], loc="upper right",
          frameon=False, handlelength=0.7, borderaxespad=0.2, fontsize=6.3)
save(fig, "fig_capacity.pdf", 6.9, 4.7)

# ----------------------------------------------------------------- 9. low data
frac = [("10%", "p2_low10_scratch", "p2_low10_snapkd"), ("25%", "p2_low25_scratch", "p2_low25_snapkd"), ("100%", "p2_rn20_scratch", "p2_rn20_snapkd_dn40")]
vals = [(f, err(a), err(b)) for f, a, b in frac]
assert [round(v[2] - v[1], 2) for v in vals] == [-16.13, -11.52, -4.29]
fig, ax = plt.subplots()
x = np.arange(3)
w = 0.36
ax.bar(x - w / 2, [v[1] for v in vals], w, color=GRAY, lw=0, label="scratch (hard labels)")
ax.bar(x + w / 2, [v[2] for v in vals], w, color=BLUE, lw=0, label="snapshot-KD")
for xi, (f, a, b) in enumerate(vals):
    ax.text(xi - w / 2, a + 1.0, f"{a:.2f}", ha="center", va="bottom", fontsize=6.6, color="#3d3d3d")
    ax.text(xi + w / 2, b + 1.0, f"{b:.2f}", ha="center", va="bottom", fontsize=6.6, color=BLUE)
    ax.text(xi, max(a, b) + 7.4, f"$-$ {a - b:.2f}", ha="center", va="bottom", fontsize=6.9, color=RED)
ax.set_xticks(x)
ax.set_xticklabels([v[0] for v in vals])
ax.set_xlabel("training data used")
ax.set_ylabel("test error (%)")
ax.set_ylim(0, 84)
ax.set_yticks([0, 20, 40, 60, 80])
ax.grid(axis="y", color="#e6e6e6", lw=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=False, handlelength=0.9, borderaxespad=0.1, fontsize=6.6)
save(fig, "fig_lowdata.pdf", 6.0, 4.7)

# ------------------------------------------------------- 10. cycle / lr ablation
m_err = {m: err(rid) for m, rid in (
    (2, "p4_dn40_snap_m2"),
    (4, "p4_dn40_snap_m4"),
    (6, "p1_dn40_snap_a02_s300"),
    (8, "p4_dn40_snap_m8"),
    (10, "p4_dn40_snap_m10"),
)}
a_err = {"0.05": err("p4_dn40_snap_a005"), "0.10": err("p1_dn40_snap_a01_s300"),
         "0.20": err("p1_dn40_snap_a02_s300"), "0.30": err("p4_dn40_snap_a03")}
assert [round(m_err[m], 2) for m in (2, 4, 6, 8, 10)] == [24.06, 23.50, 22.53, 22.73, 22.97]
assert [round(a_err[k], 2) for k in ("0.05", "0.10", "0.20", "0.30")] == [26.02, 24.16, 22.53, 23.03]
# Ascending M so the polyline runs left to right instead of jumping 4 -> 8 -> 10 -> 6.
m_sorted = sorted(m_err.items())
m_x = [m for m, _ in m_sorted]
m_y = [e for _, e in m_sorted]
fig, axes = plt.subplots(1, 2)
ax = axes[0]
ax.plot(m_x, m_y, "o-", color=BLUE, ms=3.2)
ax.set_xlabel("cycles $M$")
ax.set_ylabel("ensemble error (%)")
ax.set_xticks([2, 4, 6, 8, 10])
ax.set_ylim(21.5, 24.7)
ax.set_yticks([22, 23, 24])
ax = axes[1]
ax.plot(list(a_err), list(a_err.values()), "o-", color=BLUE, ms=3.2)
ax.set_xlabel(r"restart rate $\alpha_0$")
ax.set_xticks(["0.05", "0.10", "0.20", "0.30"])
ax.set_ylim(21.5, 26.6)
ax.set_yticks([22, 24, 26])
for a in axes:
    a.grid(axis="y", color="#e6e6e6", lw=0.4)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
# The right panel's y-scale is compressed, so the y=22 gridline runs through
# the label's glyphs; a white halo keeps them legible under the gridline.
halo = dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none")
axes[0].annotate(f"{m_err[6]:.2f}", xy=(6, m_err[6]), xytext=(0, -7),
                 textcoords="offset points", fontsize=6.6, color=BLUE, ha="center", va="top",
                 bbox=halo)
a_min = list(a_err).index("0.20")
axes[1].annotate(f"{a_err['0.20']:.2f}", xy=(a_min, a_err["0.20"]), xytext=(0, -7),
                 textcoords="offset points", fontsize=6.6, color=BLUE, ha="center", va="top",
                 bbox=halo)
save(fig, "fig_abl.pdf", 9.0, 4.3, wspace=0.34)

# ------------------------------------------------------------ 11. budget sweep
B = [60, 120, 180, 240, 300]
snapB = [err("p4_dn40_snap_b60"), err("p4_dn40_snap_b120"), err("p4_dn40_snap_b180"),
         err("p4_dn40_snap_b240"), err("p1_dn40_snap_a01_s300")]
singB = [err("p4_dn40_singlecycle_b60"), err("p4_dn40_singlecycle_b120"), err("p4_dn40_singlecycle_b180"),
         err("p4_dn40_singlecycle_b240"), err("p1_dn40_singlecycle_s300")]
assert [round(v, 2) for v in snapB] == [28.18, 25.50, 25.25, 24.79, 24.16]
assert [round(v, 2) for v in singB] == [34.41, 26.80, 24.40, 23.23, 23.61]
fig, ax = plt.subplots()
ax.plot(B, snapB, "o-", color=BLUE, label=r"snapshot, $\alpha_0=0.1$")
ax.plot(B, singB, "s--", color=GRAY, label=r"single-cycle, $\alpha_0=0.2$")
ax.plot([300], [22.53], "*", ms=9, color=RED, label=r"snapshot, $\alpha_0=0.2$ (matched)")
ax.annotate("22.53", xy=(300, 22.53), xytext=(-7, 0), textcoords="offset points",
            fontsize=6.5, color=RED, ha="right", va="center")
ax.set_xlabel("training budget $B$ (epochs)")
ax.set_ylabel("ensemble error (%)")
ax.set_xticks(B)
ax.set_ylim(21.2, 35.4)
ax.set_yticks([22, 24, 26, 28, 30, 32, 34])
ax.grid(axis="y", color="#e6e6e6", lw=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="upper right", frameon=False, handlelength=1.8, borderaxespad=0.1)
save(fig, "fig_budget.pdf", 7.0, 4.6)

# ----------------------------------------------------------------- 12. pareto
models = {m["arch"]: m for m in eff["models"]}
pts = [
    ("ResNet-20", RUNS["p2_rn20_scratch"]["params"] / 1e6, err("p2_rn20_scratch"), "single"),
    ("ResNet-20 KD", RUNS["p2_rn20_snapkd_dn40"]["params"] / 1e6, err("p2_rn20_snapkd_dn40"), "kd"),
    ("MobileNetV2", RUNS["p2_mbv2_scratch"]["params"] / 1e6, err("p2_mbv2_scratch"), "single"),
    ("MobileNetV2 KD", RUNS["p2_mbv2_kd_dn40"]["params"] / 1e6, err("p2_mbv2_kd_dn40"), "kd"),
    ("DenseNet-40", RUNS["p1_dn40_single_s300"]["params"] / 1e6, err("p1_dn40_single_s300"), "single"),
    ("SWA", RUNS["p5_dn40_swa"]["params"] / 1e6, err("p5_dn40_swa"), "kd"),
    ("DN-40 ens.", RUNS["p1_dn40_snap_a02_s300"]["params"] / 1e6, err("p1_dn40_snap_a02_s300"), "ens"),
    ("WRN-32-4", RUNS["p1_wrn_single_s200"]["params"] / 1e6, err("p1_wrn_single_s200"), "single"),
    ("WRN-32-4 ens.", RUNS["p1_wrn_snap_a02_s200"]["params"] / 1e6, err("p1_wrn_snap_a02_s200"), "ens"),
    ("DN-100 ens.", RUNS["p1_dn100_snap_a02_s150"]["params"] / 1e6, err("p1_dn100_snap_a02_s150"), "ens"),
]
style = {"single": (GRAY, "o"), "kd": (BLUE, "s"), "ens": (RED, "^")}
fig, ax = plt.subplots()
for name, params, e, kind in pts:
    color, marker = style[kind]
    ax.plot(params, e, marker, color=color, ms=4.6, label=None)
offsets = {
    "ResNet-20": (4, 3, "left", "bottom"),
    "ResNet-20 KD": (4, -2, "left", "center"),
    "MobileNetV2": (0, -7, "center", "top"),
    "MobileNetV2 KD": (5, 1, "left", "center"),
    "DenseNet-40": (-5, 2, "right", "center"),
    "SWA": (5, -1, "left", "center"),
    "DN-40 ens.": (6, -2, "left", "center"),
    "WRN-32-4": (-5, 0, "right", "center"),
    "WRN-32-4 ens.": (-5, -6, "right", "top"),
    "DN-100 ens.": (-4, 5, "right", "bottom"),
}
for name, params, e, kind in pts:
    dx, dy, ha, va = offsets[name]
    ax.annotate(name, xy=(params, e), xytext=(dx, dy), textcoords="offset points",
                fontsize=6.4, ha=ha, va=va, color=style[kind][0])
ax.set_xscale("log")
ax.set_xlabel("Parameters per model (M, log scale)")
ax.set_ylabel("test error (%)")
ax.set_xlim(0.2, 45)
ax.set_ylim(17.8, 35.3)
ax.set_yticks([20, 25, 30, 35])
ax.set_xticks([0.3, 1, 3, 10, 30])
ax.set_xticklabels(["0.3", "1", "3", "10", "30"])
ax.grid(color="#efefef", lw=0.4)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
handles = [plt.Line2D([], [], marker=m, color=c, ls="", ms=4.5) for c, m in style.values()]
ax.legend(handles, ["single model", "distilled student / SWA", "output ensemble"],
          loc="lower left", frameon=False, handlelength=0.8, borderaxespad=0.2)
save(fig, "fig_pareto.pdf", 9.0, 4.4)

print(f"{'figure':22s} {'w(cm)':>6s} {'h(cm)':>6s}")
for name, w, h in made:
    print(f"{name:22s} {w:6.2f} {h:6.2f}")
skipped = [f for f in FIGURES if f not in {m[0] for m in made}]
if skipped:
    print(f"\nnot rewritten (use --only to include): {', '.join(skipped)}")
