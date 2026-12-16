# Project Progress Log

This file records every completed milestone, experiment run, and key metric.
All numbers in the report and slides must be traceable to `results/runs/<run_id>/`.

> Historical log. Values below are the numbers printed by the original analysis
> path and may differ in the last 0.01--0.02 of top-1 from the final canonical
> table, which is now `results/canonical_metrics.json` (see
> `scripts/reconcile_metrics.py`). The report and the decks read the canonical
> table, not this log.

## Environment

- Date: 2026-11-21
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, 8.24 GB VRAM (driver 620.70.06, CUDA UMD 13.5)
- CPU: 16 logical cores; 14 GB RAM
- Python: 3.14.10 (standard GIL build)
- Package manager: uv 0.11.14, `pyproject.toml` + `uv.lock`
- PyTorch: 2.14.1+cu130, torchvision 0.29.1+cu130 (latest CUDA 13 wheels on the PyTorch index)
- Verification: `torch.cuda.is_available() == True`, bf16 supported, `torch.compile` OK,
  CUDA capability (8, 9), peak VRAM 8.24 GB.
- Dataset: CIFAR-100 downloaded through `torchvision.datasets.CIFAR100` into `data/`.
- Data protocol: stratified 45,000 train / 5,000 validation split (seed 0); the 10,000 test
  images are never used for training or model selection. This is a documented deviation
  from the 50,000-image training set used in the original papers, required by the
  validation-weighted ensemble and ablation protocols.

## Implementation Notes

- All networks use a 3x3 stride-1 stem and no initial max-pooling.
- DenseNet-40 (depth 40, growth 12, no bottleneck, compression 1.0): 1,100,476 parameters.
- DenseNet-100 (depth 100, growth 24, no bottleneck, compression 1.0): 28,283,572 parameters.
- Wide-ResNet-32-4 (5 basic blocks per stage, 4x widen): 7,422,260 parameters.
- CIFAR ResNet-20: 278,132 parameters. CIFAR MobileNetV2 (stride-1 stem): 2,351,972 parameters.
- Cyclic cosine schedule follows Eq. 2 and is stepped every mini-batch iteration.
- Hardware constraint: DenseNet-100 at batch size 64 exceeds 8 GB VRAM even with bf16
  (peak >7.6 GB) and requires gradient checkpointing that is ~3.5x slower. DenseNet-100
  training therefore uses batch size 32 (~4.1 min/epoch), documented in every run config.
- Smoke test: `scripts/smoke_test.py` passed for all five architectures, snapshot
  checkpointing, cached-logit evaluation, scratch training, and ensemble KD.


## Execution Plan and Documented Deviations

- Phase 1 DenseNet-40: five 300-epoch runs (single, NoCycle, SingleCycle, snapshot
  alpha0=0.1, snapshot alpha0=0.2), each with per-cycle checkpoints and cached
  validation/test logits.
- Phase 1 Wide-ResNet-32-4: five 200-epoch runs, same schedule matrix.
- DenseNet-100: batch size 32 (batch 64 exceeds 8 GB even in bfloat16); the
  flagship run uses a reduced 150-epoch budget (M=5 cycles of 30, restart LR 0.1 at batch 32) and is
  reported as compute-limited rather than as a literal 300-epoch reproduction.
- True ensemble: one additional independently trained DenseNet-40 (seed 1) is
  combined with two independently trained models (seeds 1 and 2) plus the seed-0 single model for a three-member true-ensemble
  reference instead of the six-member upper bound in the paper.
- KD protocol: single-teacher KD and the DenseNet-40 snapshot-KD ResNet-20 arm
  use on-the-fly teacher targets on the exact same augmented batch as the
  student. The remaining snapshot-ensemble KD arms, all Phase 5 modification
  runs, and DenseNet-100 use cached clean-image member logits (all members and
  all aggregation rules retained). The run p2_rn20_snapkd_dn40_cached is the
  static-cache control for the on-the-fly p2_rn20_snapkd_dn40 arm.
- Validation is evaluated every five epochs for long runs (snapshot epochs are
  always evaluated); test logits are collected once per checkpoint after
  training, so reported test metrics are unaffected.

## Milestones

- [x] Read `PROJECT_PLAN.md` and both reference papers.
- [x] Configure `.gitignore` (`.venv/`, `data/`, `checkpoints/`, `runs/`, `external/`, LaTeX artifacts).
- [x] Bootstrap uv project with Python 3.14 and CUDA 13 PyTorch.
- [x] Clone `gaohuang/SnapshotEnsemble` into `external/` for hyperparameter cross-checking.
- [x] Implement data pipeline, model zoo, schedules, trainer, KD module, metrics.
- [x] End-to-end smoke test.
- [x] Phase 1: DenseNet-40 reproduction. First run (single, 300 epochs): test top-1 73.79% (error 26.19%), 1.92 h, 1,100,476 params; 1.77 pp above the 24.42% reference. Candidate causes: 45k/drop_last (10% fewer optimizer steps), bf16 training, single seed. Second run (snapshot, cyclic cosine, M=6, alpha0=0.2): best individual snapshot 25.89% error; last-m ensemble of 6 reaches 22.53% test error (77.47% top-1), only +0.60 pp from the 21.93% reference, with NLL improving from 1.137 (m=1) to 0.862 (m=6). The method reproduces; the single-model baseline carries the larger protocol gap. NoCycle ensemble: 25.28% error (top-1 74.72), +0.65 pp from the 24.63% reference; all-pairs mean correlation 0.823 but last-3 correlation 0.965, and ensemble gain only +1.38 pp because the early no-cycle snapshots are weak (36.9/35.8/35.7% error). SingleCycle ensemble: 23.61% error (top-1 76.39), +1.10 pp from 22.51%, individual members 28.9-29.9% error; snapshot a0=0.2 remains best at 22.53%. Wide-ResNet-32-4: single 23.24% (-0.31 vs 23.55); snapshot a0=0.2 20.69% (-0.87 vs 21.56); snapshot a0=0.1 21.27% (+0.00 vs 21.26). WRN reproduction is within 0.9 pp and better than the reference on two of three rows. Protocol control (49k/1k split, 765 steps/epoch, 300 epochs): 26.38% test error, essentially equal to the 45k run (26.19%), so the DenseNet-40 single-model gap is not explained by split size or optimizer-step count; it is specific to that single-model run, while the snapshot ensemble remains within 0.60 pp of the reference.
- [x] Phase 1: Wide-ResNet-32-4 reproduction. Five 200-epoch runs complete; single 23.24% (-0.31 vs 23.55), NoCycle 22.52% (-0.29 vs 22.81), SingleCycle 21.50% (+0.12 vs 21.38), snapshot a0=0.1 21.27% (+0.01 vs 21.26), snapshot a0=0.2 20.69% (-0.87 vs 21.56).
- [x] Phase 1: DenseNet-100. Compute-limited B=150, batch 32, M=5: final snapshot 20.21% (published single 19.25%, delta +0.96), five-snapshot ensemble 18.93% (published 17.41%, delta +1.52), best last-m 18.86% at m=4. Per-snapshot 23.75/22.43/21.31/21.03/20.21. DenseNet-100 is the most accurate teacher in the study. True ensemble of three independently trained DenseNet-40 models: 26.19/23.35/21.95% for m=1/2/3; the six-snapshot ensemble (22.53%) is between the 2-model and 3-model true ensembles.
- [x] Phase 2: student KD matrix and low-data check. Completed: ResNet-20 scratch 33.74%, single-KD DenseNet-40 29.98% (NLL 1.492, ECE 16.56); MobileNetV2 scratch 31.30%, single-KD DenseNet-40 26.96%. Ensemble KD DenseNet-40 -> ResNet-20: 29.45% (NLL 1.238, ECE 13.93), 0.53 pp better than single KD and better calibrated. MobileNetV2 snapshot-KD (cached targets) 27.96% vs single-KD 26.96%: worse accuracy but better NLL/ECE (1.201/14.14 vs 1.376/16.11); static-cache penalty and cross-architecture fit are confounded. WRN teacher is worse for both students (ResNet-20 31.17% vs 29.98% for DenseNet-40; MobileNetV2 27.86% vs 26.96%), and WRN snapshot-KD is also worse (30.54%/29.35%). Low-data KD gains: 10% 69.11->52.98 (+16.13), 25% 52.47->40.95 (+11.52), 100% 33.74->29.45 (+4.29), monotonically widening as data shrink. DenseNet-100 KD: ResNet-20 single 31.39%, snapshot 30.97%; MobileNetV2 single 29.48%, snapshot 28.45%. Static-cache control p2_rn20_snapkd_dn40_cached: 30.15% vs on-the-fly 29.45%, a 0.70 pp cache penalty.
- [x] Phase 3: diagnostics and figures. Ensemble-size, correlation, interpolation, calibration, superclass, failure and true-ensemble analyses complete.
- [x] Phase 4: ablations. KD hyperparameters (WRN->ResNet-20, 200 epochs): T=1 33.88%, T=2 32.53%, T=8 29.89%, T=16 29.89%; gamma=0.1 31.43%, 0.3 30.51%, 0.5 30.81%, 0.7 30.96%; T=4 and gamma=0.9 baselines are the Phase 2 runs. Validation-selected best among completed: T=8, gamma=0.5. Cycle sweep: M=2 24.06%, M=4 23.50%, M=6 22.53%, M=8 22.73%, M=10 22.97%; broad optimum at 6-8 cycles. Restart-LR sweep: alpha0=0.05 26.02%, 0.1 24.16%, 0.2 22.53%, 0.3 23.03%; 0.2 optimal, matching the paper. Budget: snapshot 28.18/25.50/25.25/24.79/24.16% at B=60/120/180/240/300; single-cycle 34.41/26.80/24.40/23.23/23.61%. Snapshot wins at B<=120, single-cycle wins at B>=180, crossover between 120 and 180 epochs, reproducing the paper's budget trade-off.
- [x] Phase 5: proposed modifications. SWA teacher 24.79% error (NLL 1.047, ECE 11.32), better than the single model (26.19%) but worse than the snapshot ensemble (22.53%); SWA-trained KD student 30.04% (NLL 1.398, ECE 15.91). Completed: logit-average KD 31.00%; validation-weighted 30.21%; inverse-entropy 30.47%; logit standardisation 30.06% (ECE 34.57%); DKD 0.45/0.45 29.97% (NLL 1.321, ECE 15.01); DKD 0.225/0.675 29.98% (NLL 1.254, ECE 13.30); logit standardisation + DKD 30.64% (ECE 25.21). Incident: the first SWA run averaged current weights divided by the epoch count instead of the accumulated sum, shrinking all weights by ~51x and producing 1% accuracy. Fixed in trainer.py and kd.py; both SWA arms rerun with the corrected accumulation. Phase 5 KD arms use cached DN40 member logits; the on-the-fly DN40 ResNet-20 control is in Phase 2.
- [x] Efficiency benchmark. Params/MACs/latency/VRAM measured for all five architectures.
- [x] Report and slides. report/report.pdf (33 pages, including appendices A--F) and slides/presentation.pptx (39 slides) generated from results/; every number traceable to results/runs/*/summary.json, eval/*.npz, or results/*.json.

## Run Log (auto-generated)

<!-- RUN_TABLE_START -->

| run_id | arch | mode | regime | params | ensemble_error | ensemble_top1 | wall_time_s |
|---|---|---|---|---|---|---|---|
| p1_dn100_snap_a02_s150 | densenet100 | snapshot | -- | 28,283,572 | 18.93 | 81.07 | 709.9 min |
| p1_dn40_nocycle_s300 | densenet40 | nocycle | -- | 1,100,476 | 25.28 | 74.72 | 112.8 min |
| p1_dn40_single_49k_s300 | densenet40 | single | -- | 1,100,476 | 26.38 | 73.61 | 122.1 min |
| p1_dn40_single_s300 | densenet40 | single | -- | 1,100,476 | 26.19 | 73.79 | 114.9 min |
| p1_dn40_true_s300_seed1 | densenet40 | single | -- | 1,100,476 | 26.94 | 73.08 | 112.7 min |
| p1_dn40_true_s300_seed2 | densenet40 | single | -- | 1,100,476 | 26.44 | 73.53 | 112.0 min |
| p1_dn40_singlecycle_s300 | densenet40 | singlecycle | -- | 1,100,476 | 23.61 | 76.39 | 113.0 min |
| p4_dn40_singlecycle_b120 | densenet40 | singlecycle | -- | 1,100,476 | 26.80 | 73.20 | 44.5 min |
| p4_dn40_singlecycle_b180 | densenet40 | singlecycle | -- | 1,100,476 | 24.40 | 75.60 | 66.6 min |
| p4_dn40_singlecycle_b240 | densenet40 | singlecycle | -- | 1,100,476 | 23.23 | 76.77 | 89.3 min |
| p4_dn40_singlecycle_b60 | densenet40 | singlecycle | -- | 1,100,476 | 34.41 | 65.59 | 22.7 min |
| p1_dn40_snap_a01_s300 | densenet40 | snapshot | -- | 1,100,476 | 24.16 | 75.84 | 112.5 min |
| p1_dn40_snap_a02_s300 | densenet40 | snapshot | -- | 1,100,476 | 22.53 | 77.47 | 111.7 min |
| p4_dn40_snap_a005 | densenet40 | snapshot | -- | 1,100,476 | 26.02 | 73.98 | 110.5 min |
| p4_dn40_snap_a03 | densenet40 | snapshot | -- | 1,100,476 | 23.03 | 76.97 | 111.1 min |
| p4_dn40_snap_b120 | densenet40 | snapshot | -- | 1,100,476 | 25.50 | 74.50 | 44.6 min |
| p4_dn40_snap_b180 | densenet40 | snapshot | -- | 1,100,476 | 25.25 | 74.75 | 66.6 min |
| p4_dn40_snap_b240 | densenet40 | snapshot | -- | 1,100,476 | 24.79 | 75.21 | 88.4 min |
| p4_dn40_snap_b60 | densenet40 | snapshot | -- | 1,100,476 | 28.18 | 71.82 | 22.7 min |
| p4_dn40_snap_m10 | densenet40 | snapshot | -- | 1,100,476 | 22.97 | 77.03 | 110.8 min |
| p4_dn40_snap_m2 | densenet40 | snapshot | -- | 1,100,476 | 24.06 | 75.94 | 112.4 min |
| p4_dn40_snap_m4 | densenet40 | snapshot | -- | 1,100,476 | 23.50 | 76.50 | 112.5 min |
| p4_dn40_snap_m8 | densenet40 | snapshot | -- | 1,100,476 | 22.73 | 77.27 | 111.7 min |
| p5_dn40_swa | densenet40 | swa | -- | 1,100,476 | 24.79 | 75.23 | 111.2 min |
| p2_mbv2_kd_dn100 | mobilenetv2 | -- | single_kd | 2,351,972 | 29.48 | 70.53 | 33.4 min |
| p2_mbv2_kd_dn40 | mobilenetv2 | -- | single_kd | 2,351,972 | 26.96 | 73.09 | 51.7 min |
| p2_mbv2_kd_wrn | mobilenetv2 | -- | single_kd | 2,351,972 | 27.86 | 72.15 | 46.0 min |
| p2_mbv2_scratch | mobilenetv2 | -- | scratch | 2,351,972 | 31.30 | 68.70 | 34.1 min |
| p2_mbv2_snapkd_dn100 | mobilenetv2 | -- | ensemble_kd | 2,351,972 | 28.45 | 71.56 | 37.2 min |
| p2_mbv2_snapkd_dn40 | mobilenetv2 | -- | ensemble_kd | 2,351,972 | 27.96 | 72.03 | 33.1 min |
| p2_mbv2_snapkd_wrn | mobilenetv2 | -- | ensemble_kd | 2,351,972 | 29.34 | 70.65 | 33.1 min |
| p2_low10_scratch | resnet20 | -- | scratch | 278,132 | 69.11 | 30.93 | 2.4 min |
| p2_low10_snapkd | resnet20 | -- | ensemble_kd | 278,132 | 52.98 | 47.02 | 2.6 min |
| p2_low25_scratch | resnet20 | -- | scratch | 278,132 | 52.47 | 47.59 | 4.7 min |
| p2_low25_snapkd | resnet20 | -- | ensemble_kd | 278,132 | 40.95 | 59.05 | 5.2 min |
| p2_rn20_kd_dn100 | resnet20 | -- | single_kd | 278,132 | 31.39 | 68.62 | 17.9 min |
| p2_rn20_kd_dn40 | resnet20 | -- | single_kd | 278,132 | 29.98 | 70.01 | 39.5 min |
| p2_rn20_kd_wrn | resnet20 | -- | single_kd | 278,132 | 31.17 | 68.80 | 34.0 min |
| p2_rn20_scratch | resnet20 | -- | scratch | 278,132 | 33.74 | 66.31 | 16.5 min |
| p2_rn20_snapkd_dn100 | resnet20 | -- | ensemble_kd | 278,132 | 30.97 | 69.05 | 18.0 min |
| p2_rn20_snapkd_dn40 | resnet20 | -- | ensemble_kd | 278,132 | 29.45 | 70.57 | 151.7 min |
| p2_rn20_snapkd_dn40_cached | resnet20 | -- | ensemble_kd | 278,132 | 30.15 | 69.87 | 21.4 min |
| p2_rn20_snapkd_wrn | resnet20 | -- | ensemble_kd | 278,132 | 30.53 | 69.46 | 18.2 min |
| p4_kd_wrn_rn20_T1 | resnet20 | -- | single_kd | 278,132 | 33.88 | 66.14 | 35.0 min |
| p4_kd_wrn_rn20_T16 | resnet20 | -- | single_kd | 278,132 | 29.89 | 70.12 | 34.6 min |
| p4_kd_wrn_rn20_T2 | resnet20 | -- | single_kd | 278,132 | 32.53 | 67.49 | 34.7 min |
| p4_kd_wrn_rn20_T8 | resnet20 | -- | single_kd | 278,132 | 29.89 | 70.07 | 35.2 min |
| p4_kd_wrn_rn20_g01 | resnet20 | -- | single_kd | 278,132 | 31.43 | 68.62 | 34.2 min |
| p4_kd_wrn_rn20_g03 | resnet20 | -- | single_kd | 278,132 | 30.51 | 69.47 | 34.0 min |
| p4_kd_wrn_rn20_g05 | resnet20 | -- | single_kd | 278,132 | 30.81 | 69.22 | 36.3 min |
| p4_kd_wrn_rn20_g07 | resnet20 | -- | single_kd | 278,132 | 30.96 | 69.03 | 36.5 min |
| p5_rn20_agg_inventropy | resnet20 | -- | ensemble_kd | 278,132 | 30.47 | 69.54 | 21.8 min |
| p5_rn20_agg_logit | resnet20 | -- | ensemble_kd | 278,132 | 31.00 | 68.98 | 21.5 min |
| p5_rn20_agg_valweighted | resnet20 | -- | ensemble_kd | 278,132 | 30.21 | 69.81 | 22.0 min |
| p5_rn20_dkd_2575 | resnet20 | -- | ensemble_kd | 278,132 | 29.98 | 70.00 | 19.9 min |
| p5_rn20_dkd_5050 | resnet20 | -- | ensemble_kd | 278,132 | 29.97 | 70.00 | 21.4 min |
| p5_rn20_logitstd_dkd | resnet20 | -- | ensemble_kd | 278,132 | 30.64 | 69.36 | 19.9 min |
| p5_rn20_logitstd_prob | resnet20 | -- | ensemble_kd | 278,132 | 30.06 | 69.97 | 21.5 min |
| p5_rn20_swa_kd | resnet20 | -- | ensemble_kd | 278,132 | 30.04 | 69.98 | 19.5 min |
| p1_wrn_nocycle_s200 | wrn32_4 | nocycle | -- | 7,422,260 | 22.52 | 77.48 | 60.3 min |
| p1_wrn_single_s200 | wrn32_4 | single | -- | 7,422,260 | 23.24 | 76.75 | 61.0 min |
| p1_wrn_singlecycle_s200 | wrn32_4 | singlecycle | -- | 7,422,260 | 21.50 | 78.50 | 60.4 min |
| p1_wrn_snap_a01_s200 | wrn32_4 | snapshot | -- | 7,422,260 | 21.27 | 78.73 | 60.3 min |
| p1_wrn_snap_a02_s200 | wrn32_4 | snapshot | -- | 7,422,260 | 20.69 | 79.31 | 60.3 min |

<!-- RUN_TABLE_END -->
