#!/usr/bin/env bash
# Independent fully trained DenseNet-40 members for the true-ensemble upper
# bound (Figure 4, right).  Seed 0 is reused from the Phase 1 single model, so
# only seeds 1 and 2 need training for a 3-member curve.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_true.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_true.log
  else
    echo "=== $(date -Is) FAILED ${name} (exit $?)" | tee -a logs/queue_true.log
  fi
}

for SEED in 1 2; do
  run_one "p1_dn40_true_s300_seed${SEED}" uv run python scripts/train.py \
    --run-id "p1_dn40_true_s300_seed${SEED}" --arch densenet40 --mode single \
    --epochs 300 --cycles 1 --lr 0.1 --batch-size 64 --seed "${SEED}"
done

echo "=== $(date -Is) TRUE ENSEMBLE QUEUE COMPLETE" | tee -a logs/queue_true.log
