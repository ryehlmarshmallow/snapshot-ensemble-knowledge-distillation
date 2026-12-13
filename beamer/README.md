# `beamer/` — HUST slide deck (Snapshot Ensembles + KD on CIFAR-100)

Slide deck and speaker script for the final project. The deck uses the updated
`beamer_template_hd/beamerthemeHUST.sty` (English cover label, scoped `\vn{...}`
support), copied verbatim into this folder so the deck is self-contained.

## Build

```bash
cd beamer
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

Three passes are required: the cover title block, the frame titles and the page
numbers are TikZ `remember picture, overlay` nodes, and the outline reads the
`.toc` file written on the previous pass. A clean build produces `main.pdf`
with 24 pages (16:9, 160 × 90 mm) and no errors and no overfull boxes.

`main.tex` deliberately keeps the template's own preamble:

- `\documentclass[t, aspectratio=169]{beamer}`, `\usepackage[T5,T1]{fontenc}`,
  `\usepackage[utf8]{inputenc}`, `\usepackage{lmodern}` — pdfLaTeX, no
  XeLaTeX/LuaLaTeX, no `fontspec`, no `vietnam.sty`;
- the native margin macros (`\slideContentLeftMargin`, `\slideContentRightMargin`,
  `\hustHeaderHeight`, `\slideContentBotMargin`) and
  `\usepackage[blue, 169]{beamerthemeHUST}`;
- the native title-page positioning macros (`\titlePageTitleX`,
  `\titlePageTitleY`, `\hustTitleAlign`, …);
- the theme's own commands (`\husttitlepage`, `\resetPageCount`,
  `\showPageNumber`, `\useThinBar`/`\useThickBar`,
  `\useStyleHustFull`/`\useStyleLogoOnly`, `\hustthankyou`) and no
  `\hustintropage`/`\hustsectionpage`, no `headline`/`frametitle`/`footline`
  override and no hand-coded title slide.

## Vietnamese names (scoped, English document)

The deck is pure English: T1 is the active encoding, so hyphenation and every
generated label (`Figure`, `Table`, `Contents`, ...) stay English. Vietnamese
personal names are wrapped in `\vn{...}`, which switches to T5 only for its
argument; `lmodern` provides native vector glyphs for T1 and T5, so no
`vietnam.sty` / `vntex` dependency is needed.

```latex
\author{\texorpdfstring{%
  \vn{Đào Minh Tâm} - 202400115 \\
  \vn{Đặng Xuân Bách} - 202516664%
}{Dao Minh Tam - 202400115, Dang Xuan Bach - 202516664}}
```

The cover heading is `\hustAuthorLabel`, overridden here to `Group 21`; the
theme default is `Presented by:`. Do not leave bare Vietnamese diacritics outside
`\vn{...}` — under T1 they would be reported as missing glyphs.

## Figures

`figures/*.pdf` are generated from the project's saved artifacts only (no
hand-typed numbers, with assertions against the report values):

```bash
.venv/bin/python beamer/make_figures.py     # run from the repository root
```

Data sources: `results/canonical_metrics.json`, `results/analysis/*.json`,
`results/runs/<run_id>/metrics.jsonl`, `results/efficiency.json`, and
`snapshotkd/schedules.py` for the learning-rate curve.

## Files

| Path | Role |
| --- | --- |
| `main.tex` | the deck (cover, outline, 17 content slides, thank-you, 4 backups) |
| `main.pdf` | compiled deck, 24 pages |
| `speaker_script.md` | 2-presenter script (Đào Minh Tâm / Đặng Xuân Bách), 10–15 min, per-slide timing and cues |
| `beamerthemeHUST.sty` | copy of the updated HD theme (synced from `beamer_template_hd/`) |
| `images/` | theme assets (backgrounds, logos), untouched |
| `figures/` | 12 slide-sized vector figures generated from `results/` |
| `make_figures.py` | figure generator (reads only saved artifacts) |
