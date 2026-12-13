#!/usr/bin/env bash
# Protocol control: a 49k/1k split with 300 epochs tests how much of the
# single-model reproduction gap is due to the 45k training split and the
# correspondingly smaller number of optimizer steps.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

echo "=== $(date -Is) START p1_dn40_single_49k_s300" | tee -a logs/queue_protocol.log
if uv run python scripts/train.py --run-id p1_dn40_single_49k_s300 --arch densenet40 \
    --mode single --epochs 300 --cycles 1 --lr 0.1 --batch-size 64 --seed 0 \
    --val-fraction 0.02 --eval-every 5 > logs/p1_dn40_single_49k_s300.log 2>&1; then
  echo "=== $(date -Is) DONE p1_dn40_single_49k_s300" | tee -a logs/queue_protocol.log
else
  echo "=== $(date -Is) FAILED p1_dn40_single_49k_s300" | tee -a logs/queue_protocol.log
fi
echo "=== $(date -Is) PROTOCOL CONTROL COMPLETE" | tee -a logs/queue_protocol.log
