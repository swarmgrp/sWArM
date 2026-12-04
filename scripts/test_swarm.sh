#!/usr/bin/env bash
# sWArM on the 1,200 test seeds, replanning every 2 ticks (0.13 s), 4 shards -> runs/swarm/test.jsonl
cd "$(dirname "$0")/.."
D=runs/swarm; pids=()
for k in 0 1 2 3; do
  ./scripts/drun.sh 1 -m swarm_wam.evaluate --ckpt $D/last.pt --set test --replan 2 --device cuda \
     --shard $k --shards 4 --out $D/test_part$k.jsonl > $D/test_part$k.log 2>&1 & pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
cat $D/test_part*.jsonl > $D/test.jsonl; echo "sWArM: $(wc -l < $D/test.jsonl) episodes, fail=$fail"
