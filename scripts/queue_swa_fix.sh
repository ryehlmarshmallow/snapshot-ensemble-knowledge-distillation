#!/usr/bin/env bash
# Rerun the SWA arms with the corrected weight averaging.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_swa_fix.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_swa_fix.log
  else
    echo "=== $(date -Is) FAILED ${name}" | tee -a logs/queue_swa_fix.log
  fi
}
run_one p5_dn40_swa uv run python scripts/train.py \
  --run-id p5_dn40_swa --arch densenet40 --mode swa --epochs 300 --cycles 6 \
  --lr 0.1 --swa-start 250 --batch-size 64 --seed 0 --eval-every 5
run_one p5_rn20_swa_kd uv run python scripts/train_kd.py \
  --run-id p5_rn20_swa_kd --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz \
  --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5 --swa-start 150
echo "=== $(date -Is) SWA FIX QUEUE COMPLETE" | tee -a logs/queue_swa_fix.log
