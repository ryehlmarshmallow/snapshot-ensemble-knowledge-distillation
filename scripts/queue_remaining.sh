#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
log() { echo "=== $(date -Is) $*" | tee -a logs/queue_remaining.log; }
for stage in queue_swa_fix.sh queue_phase2.sh queue_dn100.sh queue_phase2_dn100.sh; do
  log "START ${stage}"
  if bash "scripts/${stage}"; then log "DONE ${stage}"; else log "FAILED ${stage} (exit $?)"; fi
done
log "ALL REMAINING QUEUES COMPLETE"
