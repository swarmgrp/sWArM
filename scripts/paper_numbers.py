"""Every number of the paper's result tables (sWArM, replanning every 2 ticks).
  python3 scripts/paper_numbers.py > paper/numbers.txt      (host python, no dependencies)"""
import json, math, os
from collections import defaultdict
L = lambda p: {r["seed"]: r for r in map(json.loads, open(p))}
R = dict(bc="runs/bc_full/test.jsonl", dag="runs/dagger_r2/test.jsonl", r8="runs/swarm/test_replan8.jsonl",
         sw="runs/swarm/test.jsonl", exp="runs/expert_test.jsonl",
         orca="runs/baselines/orca/test.jsonl", porca="runs/baselines/porca/test.jsonl",
         mapfw="runs/baselines/mapfw/test.jsonl", mappo="runs/baselines/mappo/test.jsonl",
         orion="runs/baselines/orion/test.jsonl")
D = {k: L(p) for k, p in R.items() if os.path.exists(p)}
S = sorted(set.intersection(*[set(d) for d in D.values()]))
print("paired seeds", len(S), "methods", list(D))
def wil(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)
def mc(b, c):
    n = b + c; k = min(b, c)
    return 1.0 if n == 0 else min(1, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
def wl(a, b, ss=S):
    x = sum(D[a][s]["success"] and not D[b][s]["success"] for s in ss); y = sum(D[b][s]["success"] and not D[a][s]["success"] for s in ss)
    return x, y, mc(x, y)
m = lambda k, f, ss=S: sum(f(D[k][s]) for s in ss) / len(ss)
succ = lambda k, ss=S: 100 * m(k, lambda r: r["success"], ss)
print("\n== main (method succ CI progress coll stalls speed  W/L vs dag  p)")
for k in D:
    n = sum(D[k][s]["success"] for s in S); lo, hi = wil(n, len(S)); x, y, p = wl(k, "dag")
    print(f"{k:6s} {succ(k):5.1f} [{lo:.0f},{hi:.0f}] {m(k, lambda r: r['progress']):.2f} {m(k, lambda r: r['collisions_per_robot_min']):.2f} "
          f"{m(k, lambda r: r['stall_events']):5.1f} {m(k, lambda r: r.get('mean_speed', 0)):.2f}  {x}/{y} p={p:.2g}")
com = [s for s in S if all(D[k][s]["success"] for k in ("dag", "sw", "exp"))]
print("time to success on", len(com), "episodes solved by dag, sw, exp:", {k: round(m(k, lambda r: r["t_success"], com), 1) for k in ("dag", "r8", "sw", "exp") if all(D[k][s]["success"] for s in com)} )
print("  (mean) dag/sw/exp", [round(sum(D[k][s]["t_success"] for s in com) / len(com), 1) for k in ("dag", "sw", "exp")])
G = lambda key: (lambda g: (g, sorted(g, key=str)))(defaultdict(list))
print("\n== grid sw/dag by task x N, W/L p per task")
cell = defaultdict(list)
for s in S: cell[(D["sw"][s]["task"], D["sw"][s]["n"])].append(s)
tasks = ["formation", "gather", "patrol", "swap", "sequence", "follow"]
for t in tasks:
    row = [f"{succ('sw', cell[(t, n)]):.0f}/{succ('dag', cell[(t, n)]):.0f}" for n in (5, 6, 8, 10)]
    ss = [s for s in S if D["sw"][s]["task"] == t]; x, y, p = wl("sw", "dag", ss)
    print(t, row, f"{x}/{y} p={p:.2g}", "task succ sw %.1f dag %.1f" % (succ("sw", ss), succ("dag", ss)))
row = []
for n in (5, 6, 8, 10):
    ss = [s for s in S if D["sw"][s]["n"] == n]; x, y, p = wl("sw", "dag", ss)
    row.append(f"{succ('sw', ss):.0f}/{succ('dag', ss):.0f} ({x}/{y} p={p:.2g})")
print("all", row, "W/L", wl("sw", "dag"))
print("\n== by map sw / dag / r8")
for w in sorted({D["sw"][s]["world"] for s in S}):
    ss = [s for s in S if D["sw"][s]["world"] == w]
    print(w, len(ss), f"{succ('sw', ss):.0f} {succ('dag', ss):.0f} {succ('r8', ss):.0f}")
print("\n== replan: r8 vs sw", wl("sw", "r8"))
print("\n== baselines vs sw (succ CI coll stalls speed W/L p)")
for k in ("sw", "orca", "porca", "orion", "mappo", "mapfw", "exp"):
    n = sum(D[k][s]["success"] for s in S); lo, hi = wil(n, len(S)); x, y, p = wl(k, "sw")
    print(f"{k:6s} {succ(k):5.1f} [{lo:.0f},{hi:.0f}] {m(k, lambda r: r['progress']):.2f} {m(k, lambda r: r['collisions_per_robot_min']):.2f} {m(k, lambda r: r['stall_events']):5.1f} {m(k, lambda r: r.get('mean_speed', 0)):.2f} {x}/{y} p={p:.2g}")
print("by task:", "  ".join(("sw", "orca", "porca", "orion", "mappo", "mapfw", "exp")))
for t in tasks:
    ss = [s for s in S if D["sw"][s]["task"] == t]
    print(t, [round(succ(k, ss)) for k in ("sw", "orca", "porca", "orion", "mappo", "mapfw", "exp")])
for n in (5, 6, 8, 10):
    ss = [s for s in S if D["sw"][s]["n"] == n]
    print("N", n, [round(succ(k, ss)) for k in ("sw", "orca", "porca", "orion", "mappo", "mapfw", "exp")])
for w in sorted({D["sw"][s]["world"] for s in S}):
    ss = [s for s in S if D["sw"][s]["world"] == w]
    print(w, [round(succ(k, ss)) for k in ("sw", "orca", "porca", "orion", "mappo", "mapfw", "exp")])
