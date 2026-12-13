#!/usr/bin/env bash
# Master sequential queue.  The single GPU is never shared: each stage starts
# only after the previous stage's queue has finished.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs

log() { echo "=== $(date -Is) $*" | tee -a logs/queue_master.log; }

log "waiting for queue_phase1_dn40.sh to finish"
while ! grep -q "PHASE1-DN40 QUEUE COMPLETE" logs/queue_phase1.log 2>/dev/null; do
  if ! pgrep -f "bash scripts/queue_phase1_dn40.sh" >/dev/null 2>&1; then
    log "phase1 DenseNet-40 queue ended without completion marker; aborting"
    exit 1
  fi
  sleep 60
done
log "phase1 DenseNet-40 queue complete"

for stage in \
  queue_post_dn40.sh \
  queue_phase1_wrn.sh \
  queue_protocol_control.sh \
  queue_true_ensemble.sh \
  queue_phase4.sh \
  queue_phase5.sh \
  queue_phase2.sh \
  queue_dn100.sh \
  queue_phase2_dn100.sh
do
  log "START ${stage}"
  if bash "scripts/${stage}"; then
    log "DONE ${stage}"
  else
    log "FAILED ${stage} (exit $?)"
  fi
done

log "ALL QUEUES COMPLETE"
