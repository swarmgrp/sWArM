#!/usr/bin/env bash
# RL baselines (graph MAPPO, ORION-adapted), 14.1 M team ticks each, after the imitation baselines. <= 4 CPUs.
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "scripts/run_baselin[e]s.sh" > /dev/null; do sleep 120; done
log "start RL"
if ! grep -q '"ticks": 1411' runs/baselines/mappo/log.jsonl 2>/dev/null; then
  log "train mappo"; ./scripts/drun.sh 4 -m swarm_wam.baselines.mappo --out runs/baselines/mappo > runs/baselines/mappo_train.log 2>&1 \
    || { log "STOP mappo"; exit 1; }
fi
log "test mappo"; DEV=cuda ./scripts/test_baseline.sh mappo mappo runs/baselines/mappo/last.pt
log "train orion"; ./scripts/drun.sh 4 -m swarm_wam.baselines.orion --out runs/baselines/orion > runs/baselines/orion_train.log 2>&1 \
  || { log "STOP orion"; exit 1; }
log "test orion"; DEV=cuda ./scripts/test_baseline.sh orion orion runs/baselines/orion/last.pt
log "RL DONE"
touch runs/baselines/ALL_DONE
