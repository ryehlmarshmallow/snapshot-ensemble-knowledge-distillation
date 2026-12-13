#!/usr/bin/env bash
# Sequential Phase 1 queue for Wide-ResNet-32-4.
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

run_one p1_wrn_single_s200 \
  uv run python scripts/train.py --run-id p1_wrn_single_s200 --arch wrn32_4 --mode single \
  --epochs 200 --cycles 1 --lr 0.1 --batch-size 64 --seed 0 --eval-every 5

run_one p1_wrn_snap_a02_s200 \
  uv run python scripts/train.py --run-id p1_wrn_snap_a02_s200 --arch wrn32_4 --mode snapshot \
  --epochs 200 --cycles 5 --lr 0.2 --batch-size 64 --seed 0 --eval-every 5

run_one p1_wrn_snap_a01_s200 \
  uv run python scripts/train.py --run-id p1_wrn_snap_a01_s200 --arch wrn32_4 --mode snapshot \
  --epochs 200 --cycles 5 --lr 0.1 --batch-size 64 --seed 0 --eval-every 5

run_one p1_wrn_nocycle_s200 \
  uv run python scripts/train.py --run-id p1_wrn_nocycle_s200 --arch wrn32_4 --mode nocycle \
  --epochs 200 --cycles 5 --lr 0.1 --batch-size 64 --seed 0 --eval-every 5

run_one p1_wrn_singlecycle_s200 \
  uv run python scripts/train.py --run-id p1_wrn_singlecycle_s200 --arch wrn32_4 --mode singlecycle \
  --epochs 200 --cycles 5 --lr 0.1 --batch-size 64 --seed 0 --eval-every 5

echo "=== $(date -Is) PHASE1-WRN QUEUE COMPLETE" | tee -a logs/queue_phase1.log
