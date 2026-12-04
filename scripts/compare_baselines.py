"""Paired comparison of every baseline with sWArM on the 1,200 test seeds.

  python3 scripts/compare_baselines.py > runs/baselines/report.txt
Pure Python (runs on the host). Exact two-sided McNemar on discordant pairs, 95 % Wilson intervals.
"""
import json
import math
import os
from collections import defaultdict

RUNS = [("sWArM (replan 2)", "runs/swarm/test.jsonl"),
        ("sWArM (replan 8)", "runs/swarm/test_replan8.jsonl"),
        ("Geodesic + ORCA", "runs/baselines/orca/test.jsonl"),
        ("Prioritized geodesic + ORCA", "runs/baselines/porca/test.jsonl"),
        ("MAPF-World (adapted)", "runs/baselines/mapfw/test.jsonl"),
        ("Graph MAPPO", "runs/baselines/mappo/test.jsonl"),
        ("ORION (adapted)", "runs/baselines/orion/test.jsonl"),
        ("Expert (privileged, centralized)", "runs/expert_test.jsonl")]


def load(p):
    return {r["seed"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    R = [(name, load(p)) for name, p in RUNS]
    R = [(n, d) for n, d in R if d]
    ref = R[0][1]
    seeds = sorted(set.intersection(*[set(d) for _, d in R]))
    print(f"paired test seeds: {len(seeds)} (methods with complete results: {', '.join(n for n, _ in R)})\n")
    mean = lambda d, f, ss: sum(f(d[s]) for s in ss) / max(len(ss), 1)
    print(f"{'method':34s} {'success %':>9s} {'95% CI':>13s} {'progress':>8s} {'coll/rob-min':>12s} {'stalls/ep':>9s} "
          f"{'speed':>6s} {'W/L vs sWArM':>13s} {'p':>8s}")
    for name, d in R:
        k = sum(d[s]["success"] for s in seeds)
        lo, hi = wilson(k, len(seeds))
        b = sum(d[s]["success"] and not ref[s]["success"] for s in seeds)
        c = sum(ref[s]["success"] and not d[s]["success"] for s in seeds)
        wl = "--" if d is ref else f"{b}/{c}"
        pv = "--" if d is ref else f"{mcnemar(b, c):.2g}"
        print(f"{name:34s} {100 * k / len(seeds):9.1f} {f'[{100 * lo:.0f},{100 * hi:.0f}]':>13s} "
              f"{mean(d, lambda r: r['progress'], seeds):8.2f} {mean(d, lambda r: r['collisions_per_robot_min'], seeds):12.2f} "
              f"{mean(d, lambda r: r['stall_events'], seeds):9.1f} {mean(d, lambda r: r.get('mean_speed', 0), seeds):6.2f} "
              f"{wl:>13s} {pv:>8s}")
    for key, label in (("task", "task"), ("n", "team size"), ("world", "map")):
        groups = defaultdict(list)
        for s in seeds:
            groups[ref[s][key]].append(s)
        print(f"\nsuccess % by {label}")
        print(f"{'':24s}" + "".join(f"{n[:14]:>15s}" for n, _ in R))
        for g in sorted(groups, key=str):
            ss = groups[g]
            print(f"{str(g):18s} n={len(ss):3d}" + "".join(f"{100 * mean(d, lambda r: r['success'], ss):15.0f}" for _, d in R))
    # time to success on the episodes every method solved
    common = [s for s in seeds if all(d[s]["success"] for _, d in R)]
    print(f"\nmedian time to success (s) on the {len(common)} episodes solved by every method")
    for name, d in R:
        v = sorted(d[s]["t_success"] for s in common)
        print(f"  {name:34s} {v[len(v) // 2] if v else float('nan'):.1f}")


if __name__ == "__main__":
    main()
