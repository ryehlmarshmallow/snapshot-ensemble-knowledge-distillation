#!/usr/bin/env bash
# Phase 5: proposed modifications and SWA comparison.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_phase5.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_phase5.log
  else
    echo "=== $(date -Is) FAILED ${name}" | tee -a logs/queue_phase5.log
  fi
}

# Aggregation rules (uniform probability average is Phase 2 p2_rn20_snapkd_dn40).
run_one p5_rn20_agg_logit uv run python scripts/train_kd.py \
  --run-id p5_rn20_agg_logit --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --aggregation logit --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p5_rn20_agg_valweighted uv run python scripts/train_kd.py \
  --run-id p5_rn20_agg_valweighted --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --aggregation val_weighted --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p5_rn20_agg_inventropy uv run python scripts/train_kd.py \
  --run-id p5_rn20_agg_inventropy --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --aggregation inv_entropy --tau 1.0 --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

# Per-snapshot logit standardization.
run_one p5_rn20_logitstd_prob uv run python scripts/train_kd.py \
  --run-id p5_rn20_logitstd_prob --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --aggregation logit_std_prob --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

# Decoupled KD.
run_one p5_rn20_dkd_5050 uv run python scripts/train_kd.py \
  --run-id p5_rn20_dkd_5050 --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --dkd-alpha 0.45 --dkd-beta 0.45 --epochs 200 --temperature 4

run_one p5_rn20_dkd_2575 uv run python scripts/train_kd.py \
  --run-id p5_rn20_dkd_2575 --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --dkd-alpha 0.225 --dkd-beta 0.675 --epochs 200 --temperature 4

run_one p5_rn20_logitstd_dkd uv run python scripts/train_kd.py \
  --run-id p5_rn20_logitstd_dkd --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --aggregation logit_std_prob --dkd-alpha 0.45 --dkd-beta 0.45 --epochs 200 --temperature 4

# Weight-space averaging (SWA) at teacher scale and as a KD student.
run_one p5_dn40_swa uv run python scripts/train.py \
  --run-id p5_dn40_swa --arch densenet40 --mode swa --epochs 300 --cycles 6 \
  --lr 0.1 --swa-start 250 --batch-size 64 --seed 0 --eval-every 5

run_one p5_rn20_swa_kd uv run python scripts/train_kd.py \
  --run-id p5_rn20_swa_kd --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5 --swa-start 150

echo "=== $(date -Is) PHASE5 QUEUE COMPLETE" | tee -a logs/queue_phase5.log
