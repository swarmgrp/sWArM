"""Generate episodes (state-only npz) with the expert, or with a policy checkpoint + mux.

  expert:  python -m swarm_sim.gen_data --out data/expert --seeds 1000000 1008000 [--shard 0 --shards 2]
  policy:  python -m swarm_sim.gen_data --out data/<round> --seeds 2000000 2001000 --policy runs/bc_full/last.pt
Seeds are disjoint by range: train/expert 1e6.., policy rounds 2e6.., 3e6.., validation 9e6.., test 9.5e6.. .
Each worker uses one core (run under `nice -n 19`, OMP_NUM_THREADS=1); resumable (existing files are skipped).
A summary line per episode is appended to <out>/episodes.jsonl.
"""
import argparse
import json
import os
import time
from pathlib import Path

from swarm_sim.episode import Episode, make_spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, required=True, help="[start, end)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--n-range", type=int, nargs=2, default=[5, 10])
    ap.add_argument("--policy", default=None, help="checkpoint: the policy drives under the mux")
    ap.add_argument("--beta-near", type=float, default=0.7)
    ap.add_argument("--beta-far", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--keep-failed", action="store_true", help="also save expert failures (flagged in meta)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = mux_cls = None
    if a.policy:
        import torch
        from swarm_wam.model import SwarmWAM, SwarmWAMConfig
        from swarm_wam.policy import DaggerMux, SwarmPolicy
        ck = torch.load(a.policy, map_location=a.device)
        model = SwarmWAM(SwarmWAMConfig(**ck["cfg"])).to(a.device)
        model.load_state_dict(ck["model"])
        policy = SwarmPolicy(model, a.device)
        mux_cls = DaggerMux
    summ = open(out / f"episodes_{a.shard}.jsonl", "a")
    for seed in range(a.seeds[0], a.seeds[1]):
        if seed % a.shards != a.shard:
            continue
        f = out / f"ep_{seed:08d}.npz"
        if f.exists():
            continue
        t0 = time.time()
        spec = make_spec(seed, n_range=tuple(a.n_range))
        mux = mux_cls(a.beta_near, a.beta_far, seed=seed) if mux_cls else None
        ep = Episode(spec, policy=policy, mux=mux)
        r = ep.run()
        r["wall_s"] = round(time.time() - t0, 2)
        if policy is not None:
            import numpy as np
            r["policy_frac"] = float(np.asarray(ep.log["policy"]).mean())
        if r["success"] or a.keep_failed or policy is not None:
            ep.save(f)
        summ.write(json.dumps(r) + "\n"); summ.flush()


if __name__ == "__main__":
    main()
