#!/usr/bin/env bash
# ORION baseline: train and test. <= 4 CPUs.
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
log "train orion"; ./scripts/drun.sh 4 -m swarm_wam.baselines.orion --out runs/baselines/orion > runs/baselines/orion_train.log 2>&1 \
   || { log "STOP orion"; exit 1; }
log "test orion"; DEV=cuda ./scripts/test_baseline.sh orion orion runs/baselines/orion/last.pt
log "ALL DONE"; touch runs/baselines/ALL_DONE
