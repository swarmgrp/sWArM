#!/usr/bin/env bash
# Runs the whole sWArM plan unattended, stage by stage, with the gates of docs/PLAN.md.
#   nohup ./scripts/run_all.sh > runs/pipeline.out 2>&1 &
# Resources: 2 cores while the SWARM-VLA Gazebo evaluation (eval_policy.py in swarmvla_dev) is running, 4 cores
# once it has finished (re-checked before every stage). Stops at the first failed gate (see runs/pipeline.log).
# Resumable: a stage whose output already exists is skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
LOG=runs/pipeline.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; exit 1; }

cores() {   # 2 cores while the D2 Gazebo evaluation runs, 4 afterwards
  if docker exec swarmvla_dev pgrep -f evaluation/eval_policy.py >/dev/null 2>&1; then
    export CPUS=2 SHARDS=2
  else
    export CPUS=4 SHARDS=4
  fi
}
stage() {   # stage <name> <plan.sh args...>
  local name=$1; shift
  cores
  log "start $name (CPUS=$CPUS SHARDS=$SHARDS)"
  ./scripts/plan.sh "$@" >> "runs/stage_$name.log" 2>&1 || die "$name failed (runs/stage_$name.log)"
  log "done  $name"
}
succ() { python3 scripts/gates.py success "$1"; }

# own-slot anchors from a greedy auction (SWARM_SLOTS=auction)
export SLOTS=${SLOTS:-auction}
# 0. expert gate on fresh seeds 90000+ for the tasks with slots (formation, gather, sequence)
for t in formation gather sequence; do
  python3 scripts/gates.py expert results/expert_gate_auction_$t.json | tee -a "$LOG" || die "expert gate ($t)"
done

# 1. expert data
stage data data
python3 scripts/gates.py data data/expert 7600 | tee -a "$LOG" || die "data gate"

# upper bound in the background: centralised Hungarian slots (own-slot anchor), same seeds, 2 extra cores
( if [ ! -f runs/bc_hungarian/val.jsonl ]; then
    [ -f data/expert_hungarian/.done ] || { SLOTS=hungarian CPUS=2 SHARDS=2 DATA_OUT=data/expert_hungarian \
        ./scripts/plan.sh data >> runs/stage_data_hungarian.log 2>&1 && touch data/expert_hungarian/.done; } || exit 1
    log "upper bound data: $(python3 scripts/gates.py data data/expert_hungarian 7600)"
    [ -f runs/bc_hungarian/last.pt ] || SLOTS=hungarian CPUS=2 DATA=data/expert_hungarian OUT=runs/bc_hungarian \
        TRAIN_X="--no-twist" ./scripts/plan.sh bc >> runs/stage_bc_hungarian.log 2>&1 || exit 1
    SLOTS=hungarian CPUS=2 SHARDS=2 CK=runs/bc_hungarian/last.pt VAL_SWEEP=0 ./scripts/plan.sh val \
        >> runs/stage_val_hungarian.log 2>&1 || exit 1
  fi
  log "upper bound bc_hungarian val success $(succ runs/bc_hungarian/val.jsonl); $(python3 scripts/gates.py slots runs/bc_hungarian/val.jsonl)" ) &
UB_PID=$!

# 2. behaviour cloning without the previous command and the twist as inputs (chosen on val, 25.0 % vs 15.3 %)
export TRAIN_X="--no-twist"
[ -f runs/bc_full/last.pt ] || OUT=runs/bc_full stage bc_full bc
[ -f runs/bc_full/val.jsonl ] && [ "$(wc -l < runs/bc_full/val.jsonl)" -ge 400 ] || CK=runs/bc_full/last.pt VAL_SWEEP=0 stage val_bc_full val
log "val bc_full success $(succ runs/bc_full/val.jsonl); $(python3 scripts/gates.py slots runs/bc_full/val.jsonl)"
# 3. offline criteria
[ -f runs/bc_full/offline.json ] || RUNS=runs/bc_full stage offline_bc offline
log "offline bc_full: $(python3 scripts/gates.py offline runs/bc_full/offline.json)"

# 4. ablations (GPU) in the background, alongside val
# they start only once the D2 evaluation has finished, so that at most 2 cores are used while it runs
( while docker exec swarmvla_dev pgrep -f evaluation/eval_policy.py >/dev/null 2>&1; do sleep 300; done
  for ab in no_msg no_plan camera_only ring_only; do
    [ -f runs/bc_$ab/last.pt ] || ABL=$ab NLE8=0 stage abl_$ab ablations
  done
  [ -f runs/bc_nle8/last.pt ] || ABL=" " NLE8=1 stage abl_nle8 ablations ) &
ABL_PID=$!

# 5. val of BC (already computed for the chosen variant)
best=runs/bc_full; best_s=$(succ runs/bc_full/val.jsonl)
log "val bc_full success $best_s"

# 6. keep the last round that does not lower val success
DATA="data/expert"
for R in 1 2 3; do
  if [ ! -f runs/dagger_r$R/last.pt ]; then PREV=$best stage dagger_r$R dagger $R; fi
  DATA="$DATA data/dagger_r$R"
  [ -f runs/dagger_r$R/val.jsonl ] || CK=runs/dagger_r$R/last.pt VAL_SWEEP=0 stage val_r$R val
  s=$(succ runs/dagger_r$R/val.jsonl)
  log "val dagger_r$R success $s (best so far $best_s, $best)"
  if python3 -c "import sys; sys.exit(0 if $s >= $best_s else 1)"; then
    best=runs/dagger_r$R; best_s=$s
  else
    log "dagger_r$R lowered val success: stop DAgger, final = $best"; break
  fi
done
FINAL=$best
log "FINAL = $FINAL (val $best_s)"
[ -f $FINAL/offline.json ] || RUNS=$FINAL DATA="$DATA" stage offline_final offline
off=$(python3 scripts/gates.py offline $FINAL/offline.json)
log "offline $FINAL: $off"

# 7. tau for stall-gated selection, chosen on val only (skipped if C1 failed)
TAU=""
if [[ $off == pass* ]]; then
  CK=$FINAL/last.pt stage val_sweep val
  TAU=$(python3 scripts/gates.py tau $FINAL)
  log "tau = $TAU (val: $(succ $FINAL/val_sel_model_$TAU.jsonl) vs plain $best_s)"
else
  log "C1 failed: gated selection is not evaluated in closed loop (pre-registered)"
fi

# 8. test, once (waits for the ablations); not run if formation or gather are still at 0 on val
python3 scripts/gates.py slots $FINAL/val.jsonl | tee -a "$LOG" || die "slots gate: formation/gather still at 0, test not run"
wait $ABL_PID || log "warning: an ablation failed (see runs/stage_abl_*.log)"
wait $UB_PID || log "warning: the Hungarian upper bound failed (see runs/stage_*hungarian.log)"
FINAL=$FINAL TAU=$TAU stage test test
FINAL=$FINAL ./scripts/plan.sh report > runs/report.txt 2>&1
log "report written: runs/report.txt"
log "ALL DONE"
