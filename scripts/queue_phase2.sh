#!/usr/bin/env bash
# Phase 2: compact-student knowledge distillation matrix and low-data check.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_phase2.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_phase2.log
  else
    echo "=== $(date -Is) FAILED ${name}" | tee -a logs/queue_phase2.log
  fi
}

# Students trained from scratch once; the same checkpoint is the reference
# for every teacher.
run_one p2_rn20_scratch uv run python scripts/train_kd.py \
  --run-id p2_rn20_scratch --student-arch resnet20 --regime scratch --epochs 200 --lr 0.1 --eval-every 5

run_one p2_mbv2_scratch uv run python scripts/train_kd.py \
  --run-id p2_mbv2_scratch --student-arch mobilenetv2 --regime scratch --epochs 200 --lr 0.1 --eval-every 5

# Single-teacher KD from the standard step-decay DenseNet-40.
run_one p2_rn20_kd_dn40 uv run python scripts/train_kd.py \
  --run-id p2_rn20_kd_dn40 --student-arch resnet20 --regime single_kd \
  --teacher-run-ids p1_dn40_single_s300 --teacher-selection single \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_mbv2_kd_dn40 uv run python scripts/train_kd.py \
  --run-id p2_mbv2_kd_dn40 --student-arch mobilenetv2 --regime single_kd \
  --teacher-run-ids p1_dn40_single_s300 --teacher-selection single \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

# Snapshot-ensemble KD from the cyclic DenseNet-40.
run_one p2_rn20_snapkd_dn40 uv run python scripts/train_kd.py \
  --run-id p2_rn20_snapkd_dn40 --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_mbv2_snapkd_dn40 uv run python scripts/train_kd.py \
  --run-id p2_mbv2_snapkd_dn40 --student-arch mobilenetv2 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

# Single-teacher KD from the standard step-decay Wide-ResNet-32-4.
run_one p2_rn20_kd_wrn uv run python scripts/train_kd.py \
  --run-id p2_rn20_kd_wrn --student-arch resnet20 --regime single_kd \
  --teacher-run-ids p1_wrn_single_s200 --teacher-selection single \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_mbv2_kd_wrn uv run python scripts/train_kd.py \
  --run-id p2_mbv2_kd_wrn --student-arch mobilenetv2 --regime single_kd \
  --teacher-run-ids p1_wrn_single_s200 --teacher-selection single \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_rn20_snapkd_wrn uv run python scripts/train_kd.py \
  --run-id p2_rn20_snapkd_wrn --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_wrn_snap_a02_s200 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_wrn_snap_a02_s200/train_logits.npz \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_mbv2_snapkd_wrn uv run python scripts/train_kd.py \
  --run-id p2_mbv2_snapkd_wrn --student-arch mobilenetv2 --regime ensemble_kd \
  --teacher-run-ids p1_wrn_snap_a02_s200 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_wrn_snap_a02_s200/train_logits.npz \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

# Low-data regularization check with the DenseNet-40 snapshot ensemble.
run_one p2_low10_scratch uv run python scripts/train_kd.py \
  --run-id p2_low10_scratch --student-arch resnet20 --regime scratch \
  --train-fraction 0.1 --epochs 200 --lr 0.1 --eval-every 5

run_one p2_low10_snapkd uv run python scripts/train_kd.py \
  --run-id p2_low10_snapkd --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --train-fraction 0.1 --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_low25_scratch uv run python scripts/train_kd.py \
  --run-id p2_low25_scratch --student-arch resnet20 --regime scratch \
  --train-fraction 0.25 --epochs 200 --lr 0.1 --eval-every 5

run_one p2_low25_snapkd uv run python scripts/train_kd.py \
  --run-id p2_low25_snapkd --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --train-fraction 0.25 --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

echo "=== $(date -Is) PHASE2 QUEUE COMPLETE" | tee -a logs/queue_phase2.log
