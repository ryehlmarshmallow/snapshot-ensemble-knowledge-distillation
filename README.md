# Snapshot Ensembles and Knowledge Distillation on CIFAR-100

Reproduction and extension of Huang et al., *Snapshot Ensembles: Train 1, Get M
for Free* (ICLR 2017) and Hinton et al., *Distilling the Knowledge in a Neural
Network* (2015), with a diagnostic, ablation, and deployment-efficiency study on
CIFAR-100.

## Environment

The project is managed with [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

PyTorch and torchvision are resolved from the CUDA 13 wheel index declared in
`pyproject.toml` (`[tool.uv.sources]`). The reference environment is an RTX 4060
Laptop GPU with 8 GB VRAM. All GPU jobs are run strictly one at a time.

## Data

CIFAR-100 is downloaded automatically into `data/` by
`torchvision.datasets.CIFAR100`. The 50,000-image training set is split once,
in a stratified way, into 45,000 training and 5,000 validation images (seed 0).
The 10,000-image test set is used only for final reporting and diagnostics.

## Repository layout

```
snapshotkd/            Python package
  data.py              CIFAR-100 loaders, stratified splits, augmentation
  models/              DenseNet-40/100, Wide-ResNet-32-4, ResNet-20, MobileNetV2
  schedules.py         iteration-level cyclic cosine and step schedules
  engine.py            training/evaluation primitives, checkpointing
  trainer.py           single / nocycle / singlecycle / snapshot / SWA drivers
  kd.py                single-teacher and snapshot-ensemble distillation
  metrics.py           accuracy, NLL, ECE, diversity, ensemble aggregation
  analysis.py          cached-logit diagnostics
scripts/               experiment queues, diagnostics, interpolation, benchmarks
results/runs/<id>/     config.json, metrics.jsonl, summary.json, eval/*.npz
checkpoints/<id>/      model snapshots and final weights
report/                LaTeX report
slides/                presentation deck
```

## Main commands

Train a DenseNet-40 snapshot ensemble (300 epochs, 6 cycles, restart LR 0.2):

```bash
uv run python scripts/train.py --run-id p1_dn40_snap_a02_s300 \
  --arch densenet40 --mode snapshot --epochs 300 --cycles 6 --lr 0.2
```

Distil the snapshot ensemble into ResNet-20:

```bash
uv run python scripts/train_kd.py --run-id p2_rn20_snapkd_dn40 \
  --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --epochs 200 --temperature 4 --gamma 0.9
```

Generate diagnostics, interpolation curves, and efficiency numbers:

```bash
uv run python scripts/analyze_phase1.py
uv run python scripts/interpolate.py --run-id p1_dn40_snap_a02_s300
uv run python scripts/benchmark_efficiency.py
uv run python scripts/collect_results.py
```

The full experiment sequence is encoded in `scripts/queue_phase1_dn40.sh`,
`queue_phase2.sh`, `queue_phase4.sh`, `queue_phase5.sh`, `queue_dn100.sh`, and
`queue_phase2_dn100.sh`, with `queue_master_tail.sh` / `queue_remaining.sh`
chaining the remaining stages. Each script runs jobs sequentially and writes
one log per run under `logs/`.

Key result artifacts:

- `results/canonical_metrics.json` - single source of truth for every reported
  metric. Rebuilt from the cached test logits by
  `scripts/reconcile_metrics.py`; defines top-1 as `100 - error` so the two
  always sum to 100.00%.
- `results/RESULTS.md` - compact human-readable results snapshot with run ids.
- `results/report_numbers.json` - consolidated numbers used by the PPTX builder
  (derived from the canonical table by `scripts/build_summary.py`).
- `results/reproduction_check.json` - published-versus-measured reproduction check.
- `results/analysis/` - diversity, calibration, error audit, interpolation, capacity-gap, KD-selection and true-ensemble analyses.
- `results/figures/` - all report figures (PDF/PNG).

Verification:

```bash
uv run python scripts/reconcile_metrics.py   # rebuild canonical metrics from cached logits
uv run python scripts/make_tables.py         # regenerate report/tables/*.tex
uv run python scripts/make_appendix_tables.py  # regenerate the appendix tables
uv run python scripts/verify_consistency.py  # top-1 + error == 100 and cited-number audit
```

## Reproducibility and deviations

- The cyclic cosine schedule follows Eq. 2 of Huang et al. and is stepped every
  mini-batch iteration.
- Main runs use seed 0; the data split is deterministic and stored under
  `results/splits/`.
- DenseNet-100 at batch size 64 exceeds the 8 GB budget even in bfloat16.
  It is trained at batch size 32, and its training budget is reduced where the
  report states so explicitly.
- Single-teacher KD and the on-the-fly DenseNet-40 snapshot-KD ResNet-20 arm
  use teacher targets on the same augmented batch as the student. The other
  ensemble-KD arms and all Phase-5 modification runs precompute clean-image
  member logits once and cache them, because six teacher forward passes per
  step otherwise dominate the budget. The cache stores every member logit, so
  every aggregation rule and temperature is applied exactly. The pair
  `p2_rn20_snapkd_dn40` (on the fly) and `p2_rn20_snapkd_dn40_cached`
  (static cache) is the controlled cache comparison.
- Every number in the report is generated from `results/runs/*/summary.json`,
  `results/runs/*/eval/*.npz`, or `results/*.json`; no results are hard-coded.

## Report and slides

- `report/report.pdf` - technical report (LaTeX).
- `slides/presentation.pptx` - presentation deck.

## References

- G. Huang, Y. Li, G. Pleiss, Z. Liu, J. E. Hopcroft, K. Q. Weinberger.
  Snapshot Ensembles: Train 1, Get M for Free. ICLR 2017.
- G. Hinton, O. Vinyals, J. Dean. Distilling the Knowledge in a Neural Network.
  NIPS Deep Learning Workshop, 2015.
