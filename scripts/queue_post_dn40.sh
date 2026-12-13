#!/usr/bin/env bash
# Diagnostics that depend only on the finished DenseNet-40 runs.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_post.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_post.log
  else
    echo "=== $(date -Is) FAILED ${name} (exit $?)" | tee -a logs/queue_post.log
  fi
}

run_one smoke_kd_onthefly uv run python scripts/train_kd.py \
  --run-id _smoke_kd_onthefly --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --epochs 1 --train-fraction 0.01 --temperature 4 --gamma 0.9 --eval-every 1
run_one smoke_cache_build uv run python scripts/build_teacher_logits.py \
  --run-id p1_dn40_snap_a02_s300 --selection snapshots \
  --output results/teacher_logits/_smoke/train_logits.npz --batch-size 64 --train-fraction 0.01
run_one smoke_kd_cached uv run python scripts/train_kd.py \
  --run-id _smoke_kd_cached --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path results/teacher_logits/_smoke/train_logits.npz \
  --epochs 1 --train-fraction 0.01 --temperature 4 --gamma 0.9 --eval-every 1

run_one interp_dn40_snap uv run python scripts/interpolate.py --run-id p1_dn40_snap_a02_s300
run_one interp_dn40_nocycle uv run python scripts/interpolate.py --run-id p1_dn40_nocycle_s300
run_one plot_interp uv run python scripts/plot_interpolation.py
run_one reeval_single_fp32 uv run python scripts/reeval_fp32.py --run-id p1_dn40_single_s300
run_one reeval_snap_fp32 uv run python scripts/reeval_fp32.py --run-id p1_dn40_snap_a02_s300
run_one reeval_nocycle_fp32 uv run python scripts/reeval_fp32.py --run-id p1_dn40_nocycle_s300
run_one efficiency uv run python scripts/benchmark_efficiency.py
run_one analyze_phase1 uv run python scripts/analyze_phase1.py
run_one diversity_table uv run python scripts/diversity_table.py
run_one reproduction_bars uv run python scripts/plot_reproduction_bars.py
run_one collect_results uv run python scripts/collect_results.py
run_one make_tables uv run python scripts/make_tables.py
run_one update_progress uv run python scripts/update_progress.py

echo "=== $(date -Is) POST-DN40 QUEUE COMPLETE" | tee -a logs/queue_post.log
