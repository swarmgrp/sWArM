#!/usr/bin/env bash
# Baselines: MAPF-World (train+test), graph MAPPO, ORION. <= 4 CPUs.
cd "$(dirname "$0")/.."
DATA="data/expert data/dagger_r1 data/dagger_r2"
log() { echo "[$(date '+%F %T')] $*"; }
log "train mapfw"; ./scripts/drun.sh 4 -m swarm_wam.baselines.mapf_world --data $DATA --out runs/baselines/mapfw \
   --workers 3 --steps 50000 > runs/baselines/mapfw_train.log 2>&1 || { log "STOP mapfw train"; exit 1; }
log "test mapfw"; DEV=cuda ./scripts/test_baseline.sh mapfw mapfw runs/baselines/mapfw/last.pt
log "train mappo"; ./scripts/drun.sh 4 -m swarm_wam.baselines.mappo --out runs/baselines/mappo > runs/baselines/mappo_train.log 2>&1 \
   || { log "STOP mappo"; exit 1; }
log "test mappo"; DEV=cuda ./scripts/test_baseline.sh mappo mappo runs/baselines/mappo/last.pt
log "train orion"; ./scripts/drun.sh 4 -m swarm_wam.baselines.orion --out runs/baselines/orion > runs/baselines/orion_train.log 2>&1 \
   || { log "STOP orion"; exit 1; }
log "test orion"; DEV=cuda ./scripts/test_baseline.sh orion orion runs/baselines/orion/last.pt
log "ALL DONE"; touch runs/baselines/ALL_DONE
