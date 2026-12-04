#!/usr/bin/env bash
# sWArM execution plan, one stage per call. NOTHING runs unless a stage is named explicitly.
#
#   ./scripts/plan.sh <stage>        stages, in order (see docs/PLAN.md for gates and estimates):
#     check        unit + pipeline tests, expert gate on held-out seeds           (~15 min, 1 core)
#     data         expert episodes, seeds 1_000_000..1_008_000                      (~1.5 h, $SHARDS cores)
#     bc           train the full model on the expert data                          (~1 h GPU)
#     ablations    no_msg, no_plan, camera_only, ring_only (same data)              (~4 h GPU, sequential)
#     offline      C1/C2 on the validation episodes, every run in runs/             (minutes)
#     val          closed loop on the 400 validation episodes (full + gated tau sweep)
#     test         closed loop on the 1200 test episodes for every condition        (~2-3 h per condition)
#     report       paired statistics (McNemar, Wilson) of every condition vs. the final model
#
# Every command runs in an EPHEMERAL sibling container of the SwarmVLA image (grp-swarm/swarmvla:latest, which
# already contains /opt/lerobot with torch/scipy/pyarrow), with this repository mounted at /work and the SWARM
# world maps mounted read-only. swarmvla_dev and SwarmVLA are not touched. CPU use is capped with --cpus and
# every process runs under nice -n 19 with OMP_NUM_THREADS=1.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
MAPS=${SWARM_MAPS_HOST:-$REPO/swarm_sim/maps}
IMAGE=${IMAGE:-grp-swarm/swarmvla:latest}
CPUS=${CPUS:-2}            # hard cap for the container (the machine also runs SWARM-VLA evaluations)
SHARDS=${SHARDS:-2}        # parallel generation / evaluation processes (<= CPUS)
GPU=${GPU:---gpus all}
STEPS=${STEPS:-20000}
BS=${BS:-256}

run() {   # run <command...> inside the ephemeral container
  docker run --rm --label swarm.plan=1 $GPU --cpus "$CPUS" --shm-size 4g -u "$(id -u):$(id -g)" \
    -v "$REPO":/work -v "$MAPS":/maps:ro -w /work \
    -e SWARM_MAPS=/maps -e SWARM_CACHE=/work/.cache -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -e PYTHONUNBUFFERED=1 -e HOME=/work/.cache/home -e SWARM_SLOTS="${SLOTS:-auction}" \
    "$IMAGE" nice -n 19 /opt/lerobot/bin/python "$@"
}

par() {   # par <n> <command...>: n shards in parallel (each gets --shard k --shards n); fails if any shard fails
  local n=$1; shift; local pids=() fail=0
  for k in $(seq 0 $((n - 1))); do run "$@" --shard "$k" --shards "$n" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  [ "$fail" = 0 ] || { echo "par: a shard failed: $*" >&2; return 1; }
}

stage=${1:-help}
case "$stage" in
  check)
    run -m tests.test_model
    run -m tests.test_render
    run -m tests.test_pipeline
    run -m tests.check_expert --per 20 --n 5 6 8 10 --seed0 90000 --out results/expert_gate_check.json
    ;;
  data)
    mkdir -p ${DATA_OUT:-data/expert}
    par "$SHARDS" -m swarm_sim.gen_data --out ${DATA_OUT:-data/expert} --seeds 1000000 ${DATA_END:-1008000}
    ;;
  bc)
    run -m swarm_wam.train --data ${DATA:-data/expert} --out ${OUT:-runs/bc_full} --steps "$STEPS" --bs "$BS" --workers "$CPUS" ${TRAIN_X:-}
    ;;
  ablations)
    for ab in ${ABL:-no_msg no_plan camera_only ring_only}; do
      run -m swarm_wam.train --data data/expert --out runs/bc_$ab --ablation $ab --steps "$STEPS" --bs "$BS" --workers "$CPUS" ${TRAIN_X:-}
    done
    # C5: trained on N <= 8 only, tested at N = 10 in the test stage
    if [ "${NLE8:-1}" = 1 ]; then run -m swarm_wam.train --data data/expert --out runs/bc_nle8 --n-range 5 8 --steps "$STEPS" --bs "$BS" --workers "$CPUS" ${TRAIN_X:-}; fi
    ;;
  offline)
    RUNS=${RUNS:-$(ls -d runs/*/)}
    for r in $RUNS; do
      [ -f "$r/last.pt" ] && run -m swarm_wam.eval_offline --ckpt "$r/last.pt" --data ${DATA:-data/expert} --out "$r/offline.json"
    done
    ;;
  val)
    CK=${CK:-runs/bc_full/last.pt}; D=$(dirname "$CK")
    par "$SHARDS" -m swarm_wam.evaluate --ckpt "$CK" --set val --out "$D/val.jsonl"
    [ "${VAL_SWEEP:-1}" = 1 ] || exit 0
    for tau in 0.3 0.5 0.7; do
      par "$SHARDS" -m swarm_wam.evaluate --ckpt "$CK" --set val --select model --tau $tau --out "$D/val_sel_model_$tau.jsonl"
    done
    ;;
  dagger)
    R=${2:?round number 1..3}; PREV=${PREV:-$([ "$R" = 1 ] && echo runs/bc_full || echo runs/dagger_r$((R - 1)))}
    S0=$((1000000 + R * 1000000))
    mkdir -p data/dagger_r$R
    # the policy runs on the GPU inside each shard; keep SHARDS small (GPU memory ~1 GB per process)
    par "$SHARDS" -m swarm_sim.gen_data --out data/dagger_r$R --seeds $S0 $((S0 + 1000)) --policy "$PREV/last.pt"
    DATA="data/expert"; for k in $(seq 1 "$R"); do DATA="$DATA data/dagger_r$k"; done
    run -m swarm_wam.train --data $DATA --out runs/dagger_r$R --init "$PREV/last.pt" --steps $((STEPS / 2)) \
        --warmup 200 --bs "$BS" --workers "$CPUS"
    ;;
  test)
    FINAL=${FINAL:-runs/dagger_r3}; TAU=${TAU:-}          # empty TAU: gated conditions skipped
    par "$SHARDS" -m swarm_wam.evaluate --expert --set test --out runs/expert_test.jsonl
    for r in "$FINAL" runs/bc_full runs/bc_no_msg runs/bc_no_plan runs/bc_camera_only runs/bc_ring_only runs/bc_nle8; do
      par "$SHARDS" -m swarm_wam.evaluate --ckpt "$r/last.pt" --set test --out "$r/test.jsonl"
    done
    if [ -n "$TAU" ]; then
      par "$SHARDS" -m swarm_wam.evaluate --ckpt "$FINAL/last.pt" --set test --select model --tau "$TAU" --out "$FINAL/test_sel_model.jsonl"
      par "$SHARDS" -m swarm_wam.evaluate --ckpt "$FINAL/last.pt" --set test --select random --tau "$TAU" --out "$FINAL/test_sel_random.jsonl"
    fi
    par "$SHARDS" -m swarm_wam.evaluate --ckpt "$FINAL/last.pt" --set test --no-msg --out "$FINAL/test_noradio.jsonl"
    ;;
  testone)   # one checkpoint on the 1200 test episodes -> <run>/test.jsonl
    CK=${CK:?checkpoint}; par "$SHARDS" -m swarm_wam.evaluate --ckpt "$CK" --set test --out "$(dirname "$CK")/test.jsonl"
    ;;
  compare)   # compare A.jsonl B.jsonl (paired McNemar + Wilson)
    run -m swarm_wam.evaluate --compare "$2" "$3"
    ;;
  report)
    FINAL=${FINAL:-runs/dagger_r3}
    for other in runs/expert_test.jsonl runs/bc_full/test.jsonl runs/bc_no_msg/test.jsonl runs/bc_no_plan/test.jsonl \
                 runs/bc_camera_only/test.jsonl runs/bc_ring_only/test.jsonl \
                 "$FINAL/test_sel_model.jsonl" "$FINAL/test_sel_random.jsonl" "$FINAL/test_noradio.jsonl"; do
      [ -f "$other" ] && { echo "== $FINAL/test.jsonl vs $other"; run -m swarm_wam.evaluate --compare "$FINAL/test.jsonl" "$other"; }
    done
    ;;
  *)
    sed -n '2,16p' "$0"; exit 1 ;;
esac
