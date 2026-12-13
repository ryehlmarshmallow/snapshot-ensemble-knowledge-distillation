#!/usr/bin/env bash
# DenseNet-100 distillation (cached soft targets) and a static-cache control.
# Runs after queue_dn100.sh has produced the DenseNet-100 checkpoints and cache.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

run_one() {
  local name="$1"; shift
  echo "=== $(date -Is) START ${name}" | tee -a logs/queue_phase2_dn100.log
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "=== $(date -Is) DONE ${name}" | tee -a logs/queue_phase2_dn100.log
  else
    echo "=== $(date -Is) FAILED ${name} (exit $?)" | tee -a logs/queue_phase2_dn100.log
  fi
}

DN100_RUN="${DN100_RUN:-p1_dn100_snap_a02_s150}"
DN100_CACHE="results/teacher_logits/${DN100_RUN}/train_logits.npz"

if [ ! -f "${DN100_CACHE}" ]; then
  echo "=== $(date -Is) ABORT: ${DN100_CACHE} missing" | tee -a logs/queue_phase2_dn100.log
  exit 1
fi

run_one p2_rn20_kd_dn100 uv run python scripts/train_kd.py \
  --run-id p2_rn20_kd_dn100 --student-arch resnet20 --regime single_kd \
  --teacher-run-ids "${DN100_RUN}" --teacher-selection single \
  --teacher-cache-path "${DN100_CACHE}" --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_rn20_snapkd_dn100 uv run python scripts/train_kd.py \
  --run-id p2_rn20_snapkd_dn100 --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids "${DN100_RUN}" --teacher-selection snapshots \
  --teacher-cache-path "${DN100_CACHE}" --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_mbv2_kd_dn100 uv run python scripts/train_kd.py \
  --run-id p2_mbv2_kd_dn100 --student-arch mobilenetv2 --regime single_kd \
  --teacher-run-ids "${DN100_RUN}" --teacher-selection single \
  --teacher-cache-path "${DN100_CACHE}" --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

run_one p2_mbv2_snapkd_dn100 uv run python scripts/train_kd.py \
  --run-id p2_mbv2_snapkd_dn100 --student-arch mobilenetv2 --regime ensemble_kd \
  --teacher-run-ids "${DN100_RUN}" --teacher-selection snapshots \
  --teacher-cache-path "${DN100_CACHE}" --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5

# Static-cache control: the same DenseNet-40 snapshot ensemble as the on-the-fly
# run, but with clean-image cached targets.  This isolates the cache penalty
# from the DenseNet-100 capacity effect.
CONTROL_CACHE="results/teacher_logits/p1_dn40_snap_a02_s300/train_logits.npz"
if [ ! -f "${CONTROL_CACHE}" ]; then
  run_one cache_dn40_control uv run python scripts/build_teacher_logits.py \
    --run-id p1_dn40_snap_a02_s300 --selection snapshots \
    --output "${CONTROL_CACHE}" --batch-size 64
fi

run_one p2_rn20_snapkd_dn40_cached uv run python scripts/train_kd.py \
  --run-id p2_rn20_snapkd_dn40_cached --student-arch resnet20 --regime ensemble_kd \
  --teacher-run-ids p1_dn40_snap_a02_s300 --teacher-selection snapshots \
  --teacher-cache-path "${CONTROL_CACHE}" --epochs 200 --temperature 4 --gamma 0.9 --eval-every 5


# Final analysis: regenerate every table, figure, deck, and progress log from
# the complete set of logged runs once all GPU jobs are finished.
run_one final_collect uv run python scripts/collect_results.py
run_one final_summary uv run python scripts/build_summary.py
run_one final_phase1 uv run python scripts/analyze_phase1.py
run_one final_kd uv run python scripts/analyze_kd.py
run_one final_failures uv run python scripts/analyze_failures.py
run_one final_capacity uv run python scripts/capacity_gap.py
run_one final_failure_examples uv run python scripts/plot_failure_examples.py
run_one final_calibration uv run python scripts/calibration_table.py
run_one final_diversity uv run python scripts/diversity_table.py
run_one final_errors uv run python scripts/error_audit_table.py
run_one final_kd_selection uv run python scripts/select_kd_hyperparams.py
run_one final_pareto uv run python scripts/plot_pareto.py
run_one final_ablations uv run python scripts/plot_ablations.py
run_one final_tables uv run python scripts/make_tables.py
run_one final_reportcheck uv run python scripts/verify_reproduction.py
run_one final_slides uv run python scripts/build_slides.py
run_one final_progress uv run python scripts/update_progress.py

echo "=== $(date -Is) PHASE2-DN100 QUEUE COMPLETE" | tee -a logs/queue_phase2_dn100.log
