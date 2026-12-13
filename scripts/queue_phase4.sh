#!/usr/bin/env bash
# Phase 4: one-variable-at-a-time ablations on the DenseNet-40 workhorse and
# a KD hyperparameter sweep with the Wide-ResNet-32-4 teacher.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_phase4.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_phase4.log
  else
    echo "=== $(date -Is) FAILED ${name}" | tee -a logs/queue_phase4.log
  fi
}

# 1) Cycle count M at fixed B=300, alpha0=0.2 (M=6 is Phase 1).
for M in 2 4 8 10; do
  run_one "p4_dn40_snap_m${M}" uv run python scripts/train.py \
    --run-id "p4_dn40_snap_m${M}" --arch densenet40 --mode snapshot \
    --epochs 300 --cycles "${M}" --lr 0.2 --batch-size 64 --seed 0 --eval-every 5
done

# 2) Restart learning rate at fixed B=300, M=6 (0.1 and 0.2 are Phase 1).
for spec in "0.05:a005" "0.3:a03"; do
  A="${spec%%:*}"; TAG="${spec##*:}"
  run_one "p4_dn40_snap_${TAG}" uv run python scripts/train.py \
    --run-id "p4_dn40_snap_${TAG}" --arch densenet40 --mode snapshot \
    --epochs 300 --cycles 6 --lr "${A}" --batch-size 64 --seed 0 --eval-every 5
done

# 3) Training budget at fixed M=6, alpha0=0.1 (B=300 is Phase 1).
for B in 60 120 180 240; do
  run_one "p4_dn40_snap_b${B}" uv run python scripts/train.py \
    --run-id "p4_dn40_snap_b${B}" --arch densenet40 --mode snapshot \
    --epochs "${B}" --cycles 6 --lr 0.1 --batch-size 64 --seed 0 --eval-every 5
done

# 3b) SingleCycle budget sweep at the same budgets (Figure 4 middle).
for B in 60 120 180 240; do
  run_one "p4_dn40_singlecycle_b${B}" uv run python scripts/train.py \
    --run-id "p4_dn40_singlecycle_b${B}" --arch densenet40 --mode singlecycle \
    --epochs "${B}" --cycles 6 --lr 0.2 --batch-size 64 --seed 0 --eval-every 5
done

# 4) KD temperature and loss weight (WRN single teacher -> ResNet-20).
for T in 1 2 8 16; do
  run_one "p4_kd_wrn_rn20_T${T}" uv run python scripts/train_kd.py \
    --run-id "p4_kd_wrn_rn20_T${T}" --student-arch resnet20 --regime single_kd \
    --teacher-run-ids p1_wrn_single_s200 --teacher-selection single \
    --epochs 200 --temperature "${T}" --gamma 0.9 --eval-every 5
done
for G in 0.1 0.3 0.5 0.7; do
  run_one "p4_kd_wrn_rn20_g${G/./}" uv run python scripts/train_kd.py \
    --run-id "p4_kd_wrn_rn20_g${G/./}" --student-arch resnet20 --regime single_kd \
    --teacher-run-ids p1_wrn_single_s200 --teacher-selection single \
    --epochs 200 --temperature 4 --gamma "${G}" --eval-every 5
done

echo "=== $(date -Is) PHASE4 QUEUE COMPLETE" | tee -a logs/queue_phase4.log
