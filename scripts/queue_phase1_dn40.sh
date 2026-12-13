#!/usr/bin/env bash
# Sequential Phase 1 queue for DenseNet-40. GPU jobs must never overlap.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_phase1.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_phase1.log
  else
    echo "=== $(date -Is) FAILED ${name} (exit $?)" | tee -a logs/queue_phase1.log
  fi
}

run_one p1_dn40_single_s300 \
  uv run python scripts/train.py --run-id p1_dn40_single_s300 --arch densenet40 --mode single \
  --epochs 300 --cycles 1 --lr 0.1 --batch-size 64 --seed 0

run_one p1_dn40_snap_a02_s300 \
  uv run python scripts/train.py --run-id p1_dn40_snap_a02_s300 --arch densenet40 --mode snapshot \
  --epochs 300 --cycles 6 --lr 0.2 --batch-size 64 --seed 0

run_one p1_dn40_snap_a01_s300 \
  uv run python scripts/train.py --run-id p1_dn40_snap_a01_s300 --arch densenet40 --mode snapshot \
  --epochs 300 --cycles 6 --lr 0.1 --batch-size 64 --seed 0

run_one p1_dn40_nocycle_s300 \
  uv run python scripts/train.py --run-id p1_dn40_nocycle_s300 --arch densenet40 --mode nocycle \
  --epochs 300 --cycles 6 --lr 0.1 --batch-size 64 --seed 0

run_one p1_dn40_singlecycle_s300 \
  uv run python scripts/train.py --run-id p1_dn40_singlecycle_s300 --arch densenet40 --mode singlecycle \
  --epochs 300 --cycles 6 --lr 0.1 --batch-size 64 --seed 0

echo "=== $(date -Is) PHASE1-DN40 QUEUE COMPLETE" | tee -a logs/queue_phase1.log
