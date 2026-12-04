#!/usr/bin/env bash
# test_baseline.sh <name> <baseline> [ckpt] : 1,200 test episodes in SHARDS containers (1 CPU each), resumable
cd "$(dirname "$0")/.."
NAME=$1; B=$2; CK=${3:-}; SH=${SHARDS:-4}; SET=${SET:-test}
mkdir -p runs/baselines/$NAME
pids=()
for k in $(seq 0 $((SH - 1))); do
  ./scripts/drun.sh 1 -m swarm_wam.evaluate --baseline $B ${CK:+--ckpt $CK} --set $SET --device ${DEV:-cpu} \
     --shard $k --shards $SH --out runs/baselines/$NAME/${SET}_part$k.jsonl > runs/baselines/$NAME/${SET}_part$k.log 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
cat runs/baselines/$NAME/${SET}_part*.jsonl > runs/baselines/$NAME/$SET.jsonl
echo "$NAME $SET: $(wc -l < runs/baselines/$NAME/$SET.jsonl) episodes, fail=$fail"
