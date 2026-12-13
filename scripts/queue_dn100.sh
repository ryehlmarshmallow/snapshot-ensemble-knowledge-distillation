#!/usr/bin/env bash
# DenseNet-100 flagship run under the 8 GB constraint.
#
# Batch size 64 cannot fit (peak >7.6 GB), and checkpointing every dense block
# is ~3.5x slower; batch 32 without checkpointing is the fastest correct option
# on this GPU.  The budget is reduced to 150 epochs (3 cycles of 50) so that
# the flagship and its distillation experiments are feasible in one session.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_dn100.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_dn100.log
  else
    echo "=== $(date -Is) FAILED ${name} (exit $?)" | tee -a logs/queue_dn100.log
  fi
}

run_one p1_dn100_snap_a02_s150 \
  uv run python scripts/train.py --run-id p1_dn100_snap_a02_s150 --arch densenet100 --mode snapshot \
  --epochs 150 --cycles 5 --lr 0.1 --batch-size 32 --seed 0 --eval-every 5

run_one cache_dn100_teachers \
  uv run python scripts/build_teacher_logits.py --run-id p1_dn100_snap_a02_s150 \
  --selection snapshots --output results/teacher_logits/p1_dn100_snap_a02_s150/train_logits.npz \
  --batch-size 64

echo "=== $(date -Is) DN100 QUEUE COMPLETE" | tee -a logs/queue_dn100.log
