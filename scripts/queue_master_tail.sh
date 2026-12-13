#!/usr/bin/env bash
# Remaining stages after the Phase 4 kill/restart: Phase 5 -> Phase 2 ->
# DenseNet-100 -> DenseNet-100 KD.  Strictly serialized.
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
log() { echo "=== $(date -Is) $*" | tee -a logs/queue_master_tail.log; }
for stage in queue_phase5.sh queue_phase2.sh queue_dn100.sh queue_phase2_dn100.sh; do
  log "START ${stage}"
  if bash "scripts/${stage}"; then log "DONE ${stage}"; else log "FAILED ${stage} (exit $?)"; fi
done
log "ALL REMAINING QUEUES COMPLETE"
