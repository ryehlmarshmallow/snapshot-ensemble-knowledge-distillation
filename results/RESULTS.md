# Results snapshot

All values are top-1 test error (%) on the untouched 10k CIFAR-100 test split,
unless stated otherwise. Every row is traceable to
`results/runs/<run_id>/eval/test_logits.npz` through
`results/canonical_metrics.json`; the canonical table defines top-1 as
`100 - error` so the two columns always sum to 100.00%.

## Phase 1 - reproduction (DenseNet-40, 300 epochs)

| Configuration | Run id | Error (%) | Published (%) | Delta (pp) |
|---|---|---|---|---|
| Single, step decay | `p1_dn40_single_s300` | 26.19 | 24.42 | +1.77 |
| NoCycle | `p1_dn40_nocycle_s300` | 25.28 | 24.63 | +0.65 |
| SingleCycle | `p1_dn40_singlecycle_s300` | 23.61 | 22.51 | +1.10 |
| Snapshot, alpha0=0.1 | `p1_dn40_snap_a01_s300` | 24.16 | 23.34 | +0.82 |
| Snapshot, alpha0=0.2 | `p1_dn40_snap_a02_s300` | 22.53 | 21.93 | +0.60 |

## Phase 1 - Wide-ResNet-32-4 (200 epochs)

| Configuration | Run id | Error (%) | Published (%) | Delta (pp) |
|---|---|---|---|---|
| Single | `p1_wrn_single_s200` | 23.24 | 23.55 | -0.31 |
| NoCycle | `p1_wrn_nocycle_s200` | 22.52 | 22.81 | -0.29 |
| SingleCycle | `p1_wrn_singlecycle_s200` | 21.50 | 21.38 | +0.12 |
| Snapshot, alpha0=0.1 | `p1_wrn_snap_a01_s200` | 21.27 | 21.26 | +0.01 |
| Snapshot, alpha0=0.2 | `p1_wrn_snap_a02_s200` | 20.69 | 21.56 | -0.87 |

## Phase 2 - distillation matrix

| Student | Supervision | Run id | Error (%) | NLL | ECE (%) |
|---|---|---|---|---|---|
| ResNet-20 | Scratch | `p2_rn20_scratch` | 33.74 | 1.481 | 15.47 |
| ResNet-20 | Single KD, DenseNet-40 | `p2_rn20_kd_dn40` | 29.98 | 1.492 | 16.56 |
| ResNet-20 | Snapshot KD, DenseNet-40 | `p2_rn20_snapkd_dn40` | 29.45 | 1.238 | 13.93 |
| ResNet-20 | Snapshot KD, DenseNet-40 (cached control) | `p2_rn20_snapkd_dn40_cached` | 30.15 | 1.393 | 15.87 |
| ResNet-20 | Single KD, WRN-32-4 | `p2_rn20_kd_wrn` | 31.17 | 1.582 | 18.28 |
| ResNet-20 | Snapshot KD, WRN-32-4 (cached) | `p2_rn20_snapkd_wrn` | 30.53 | 1.681 | 18.75 |
| MobileNetV2 | Scratch | `p2_mbv2_scratch` | 31.30 | 1.408 | 15.13 |
| MobileNetV2 | Single KD, DenseNet-40 | `p2_mbv2_kd_dn40` | 26.96 | 1.376 | 16.11 |
| MobileNetV2 | Snapshot KD, DenseNet-40 (cached) | `p2_mbv2_snapkd_dn40` | 27.96 | 1.201 | 14.14 |
| MobileNetV2 | Single KD, WRN-32-4 | `p2_mbv2_kd_wrn` | 27.86 | 1.512 | 17.63 |
| MobileNetV2 | Snapshot KD, WRN-32-4 (cached) | `p2_mbv2_snapkd_wrn` | 29.34 | 1.608 | 18.58 |
| ResNet-20 | Single KD, DenseNet-100 | `p2_rn20_kd_dn100` | 31.39 | 1.737 | 19.63 |
| ResNet-20 | Snapshot KD, DenseNet-100 | `p2_rn20_snapkd_dn100` | 30.97 | 1.665 | 19.12 |
| MobileNetV2 | Single KD, DenseNet-100 | `p2_mbv2_kd_dn100` | 29.48 | 1.630 | 18.78 |
| MobileNetV2 | Snapshot KD, DenseNet-100 | `p2_mbv2_snapkd_dn100` | 28.45 | 1.508 | 17.74 |

## Low-data check (ResNet-20, DenseNet-40 snapshot teacher)

| Training fraction | Scratch (%) | Snapshot KD (%) | Gain (pp) |
|---|---|---|---|
| 10% | 69.11 | 52.98 | +16.13 |
| 25% | 52.47 | 40.95 | +11.52 |
| 100% | 33.74 | 29.45 | +4.29 |

## Phase 4 - ablations (DenseNet-40)

| Configuration | Run id | Error (%) |
|---|---|---|
| M=2 | `p4_dn40_snap_m2` | 24.06 |
| M=4 | `p4_dn40_snap_m4` | 23.50 |
| M=6 | `p1_dn40_snap_a02_s300` | 22.53 |
| M=8 | `p4_dn40_snap_m8` | 22.73 |
| M=10 | `p4_dn40_snap_m10` | 22.97 |
| alpha0=0.05 | `p4_dn40_snap_a005` | 26.02 |
| alpha0=0.10 | `p1_dn40_snap_a01_s300` | 24.16 |
| alpha0=0.20 | `p1_dn40_snap_a02_s300` | 22.53 |
| alpha0=0.30 | `p4_dn40_snap_a03` | 23.03 |

Budget sweep (M=6): snapshot 28.18/25.50/25.25/24.79/24.16 at B=60/120/180/240/300;
single-cycle 34.41/26.80/24.40/23.23/23.61. The snapshot sweep uses alpha0=0.1 and
the single-cycle sweep alpha0=0.2, so the apparent B>=180 crossover is confounded
by the restart rate; at matched alpha0=0.2 and B=300 the snapshot ensemble is
better (22.53 vs 23.61). Snapshot wins at B<=120, single-cycle at B>=180 only
under the mismatched restart rates.

KD hyperparameters (WRN teacher, ResNet-20): T=1 33.88, T=2 32.53, T=4 31.17,
T=8 29.89, T=16 29.89; gamma=0.1 31.43, 0.3 30.51, 0.5 30.81, 0.7 30.96,
0.9 31.17. Validation selects T=8 and gamma=0.5.

## Phase 5 - modifications (ResNet-20, DenseNet-40 teacher)

| Target / method | Run id | Error (%) | NLL | ECE (%) |
|---|---|---|---|---|
| Uniform probability (on-the-fly baseline) | `p2_rn20_snapkd_dn40` | 29.45 | 1.238 | 13.93 |
| Uniform probability (cached baseline) | `p2_rn20_snapkd_dn40_cached` | 30.15 | 1.393 | 15.87 |
| Logit average | `p5_rn20_agg_logit` | 31.00 | 1.443 | 16.63 |
| Validation-weighted | `p5_rn20_agg_valweighted` | 30.21 | 1.368 | 15.34 |
| Inverse-entropy weighted | `p5_rn20_agg_inventropy` | 30.47 | 1.418 | 16.39 |
| Logit standardisation | `p5_rn20_logitstd_prob` | 30.06 | 1.580 | 34.57 |
| DKD 0.45/0.45 | `p5_rn20_dkd_5050` | 29.97 | 1.321 | 15.01 |
| DKD 0.225/0.675 | `p5_rn20_dkd_2575` | 29.98 | 1.254 | 13.30 |
| Logit std. + DKD | `p5_rn20_logitstd_dkd` | 30.64 | 1.414 | 25.21 |
| SWA teacher (DenseNet-40, one model) | `p5_dn40_swa` | 24.79 | 1.047 | 11.32 |
| SWA-trained KD student | `p5_rn20_swa_kd` | 30.04 | 1.398 | 15.91 |

## DenseNet-100 (compute-limited: B=150, batch 32, M=5, alpha0=0.1)

| Configuration | Run id | Error (%) | Published (%) | Delta (pp) |
|---|---|---|---|---|
| Final snapshot | `p1_dn100_snap_a02_s150` | 20.21 | 20.25 (single) | -0.04 |
| Five-snapshot ensemble | `p1_dn100_snap_a02_s150` | 18.93 | 17.41 | +1.52 |
| Best last-m (m=4) | `p1_dn100_snap_a02_s150` | 18.86 | -- | -- |

Per-snapshot errors: 23.75, 22.43, 21.31, 21.03, 20.21. The budget is half
the published one and each cycle is only 30 epochs, so the ensemble gap is
expected to be larger than for DenseNet-40 or Wide-ResNet-32-4.

## Efficiency (RTX 4060 Laptop, bf16)

| Model | Params (M) | MACs (G) | Latency b1 (ms) | Latency b64 (ms) | Peak VRAM (MB) |
|---|---|---|---|---|---|
| DenseNet-40 | 1.10 | 0.28 | 5.01 | 10.20 | 40 |
| WRN-32-4 | 7.42 | 1.07 | 3.96 | 8.44 | 48 |
| DenseNet-100 | 28.28 | 7.27 | 11.73 | 164.09 | 352 |
| ResNet-20 | 0.28 | 0.04 | 1.97 | 2.03 | 11 |
| MobileNetV2 | 2.35 | 0.02 | 4.34 | 4.53 | 24 |

MACs are reported; the benchmark counter records FLOPs = 2 x MACs.
