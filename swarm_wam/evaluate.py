"""Closed-loop evaluation on fixed seed sets (paired across conditions), and paired statistics.

  python -m swarm_wam.evaluate --ckpt runs/bc_full/last.pt --set val --out runs/bc_full/eval_val.jsonl
  python -m swarm_wam.evaluate --expert --set test --out runs/expert/eval_test.jsonl
  python -m swarm_wam.evaluate --compare A.jsonl B.jsonl          # exact McNemar + Wilson, per N and pooled
Sets: val = seeds 9_000_000 + k (400 episodes), test = 9_500_000 + k (50 per task and N in {5, 6, 8, 10}).
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from swarm_sim.episode import Episode, make_spec
from swarm_sim.tasks import TASKS

NS_TEST = (5, 6, 8, 10)


def seed_set(name):
    """(seed, n, task) triples; task and N are fixed per seed so every condition sees identical episodes."""
    if name == "val":
        return [(9_000_000 + k, NS_TEST[k % 4], TASKS[(k // 4) % 6]) for k in range(400)]
    if name == "test":
        return [(9_500_000 + k, NS_TEST[k % 4], TASKS[(k // 4) % 6]) for k in range(1200)]
    if name == "val24":                       # first 24 validation seeds (every task x N once): quick checks
        return seed_set("val")[:24]
    if name == "smoke":
        return [(9_900_000 + k, NS_TEST[k % 4], TASKS[k % 6]) for k in range(6)]
    raise ValueError(name)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def mcnemar(a, b):
    """Exact two-sided McNemar (sign test on discordant pairs)."""
    from scipy.stats import binomtest
    n01 = int(((~a) & b).sum()); n10 = int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n10, n01, p


def compare(fa, fb):
    A = {json.loads(l)["seed"]: json.loads(l) for l in open(fa)}
    B = {json.loads(l)["seed"]: json.loads(l) for l in open(fb)}
    seeds = sorted(set(A) & set(B))
    groups = defaultdict(list)
    for s in seeds:
        groups[f"N={A[s]['n']}"].append(s)
        groups[A[s]["task"]].append(s)
        groups["pooled"].append(s)
    print(f"{'group':12s} {'n':>5s} {'A':>18s} {'B':>18s} {'A>B':>5s} {'B>A':>5s} {'p':>7s}")
    for g, ss in sorted(groups.items()):
        a = np.array([A[s]["success"] for s in ss]); b = np.array([B[s]["success"] for s in ss])
        pa, la, ua = wilson(a.sum(), len(a)); pb, lb, ub = wilson(b.sum(), len(b))
        n10, n01, p = mcnemar(a, b)
        print(f"{g:12s} {len(ss):5d} {pa:.2f} [{la:.2f},{ua:.2f}] {pb:.2f} [{lb:.2f},{ub:.2f}] {n10:5d} {n01:5d} {p:7.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--set", default="val")
    ap.add_argument("--out", default=None)
    ap.add_argument("--select", default=None, choices=[None, "model", "random"])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--p-drop", type=float, default=0.0)
    ap.add_argument("--no-msg", action="store_true", help="deployment without radio")
    ap.add_argument("--replan", type=int, default=8, help="sWArM replanning period in ticks (default 8 = 0.53 s)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--baseline", default=None,
                    help="orca | porca | mapfw | mappo | orion (learned ones need --ckpt)")
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    policy = None
    if a.baseline:
        from swarm_wam.baselines.registry import make_policy
        policy = make_policy(a.baseline, a.ckpt, a.device)
    elif not a.expert:
        import torch
        from swarm_wam.model import SwarmWAM, SwarmWAMConfig
        from swarm_wam.policy import SwarmPolicy
        ck = torch.load(a.ckpt, map_location=a.device)
        model = SwarmWAM(SwarmWAMConfig(**ck["cfg"])).to(a.device)
        model.load_state_dict(ck["model"])
        policy = SwarmPolicy(model, a.device, replan=a.replan, select=a.select, tau=a.tau,
                             p_drop=1.0 if a.no_msg else a.p_drop)
    out = Path(a.out) if a.out else None
    done = set()
    if out and out.exists():
        done = {json.loads(l)["seed"] for l in open(out)}
    f = open(out, "a") if out else None
    for k, (seed, n, task) in enumerate(seed_set(a.set)):
        if k % a.shards != a.shard or seed in done:
            continue
        spec = make_spec(seed, n=n, task=task)
        ep = Episode(spec, policy=policy, record=True)
        r = ep.run()
        sp = np.hypot(np.asarray(ep.log["vel"])[..., 0], np.asarray(ep.log["vel"])[..., 1])
        r["mean_speed"] = float(sp.mean())
        r["collisions_per_robot_min"] = r["collisions"] / max(n * r["ticks"] / 15 / 60, 1e-9)
        if policy is not None:
            r["n_select"] = getattr(policy, "n_select", 0)
        print(json.dumps(r), flush=True)
        if f:
            f.write(json.dumps(r) + "\n"); f.flush()


if __name__ == "__main__":
    main()
