"""Expert gate: success, time, collisions and wall-clock per (task, N). Not data generation (nothing is saved
unless --save DIR). Usage: python -m tests.check_expert --per 2 --n 5 10 [--tasks swap ...] [--seed0 0]"""
import argparse
import json
import time
from collections import defaultdict

import numpy as np

from swarm_sim.episode import Episode, make_spec
from swarm_sim.tasks import TASKS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--n", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--save", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    agg = defaultdict(list)
    rows = []
    seed = a.seed0
    for task in a.tasks:
        for n in a.n:
            for _ in range(a.per):
                seed += 1
                t0 = time.perf_counter()
                spec = make_spec(seed, n=n, task=task)
                t1 = time.perf_counter()
                ep = Episode(spec, record=a.save is not None)
                r = ep.run()
                t2 = time.perf_counter()
                r.update(gen_s=round(t1 - t0, 2), run_s=round(t2 - t1, 2))
                if a.save:
                    ep.save(f"{a.save}/ep_{seed:07d}.npz")
                rows.append(r)
                agg[(task, n)].append(r)
                print(json.dumps(r), flush=True)
    print("\nsummary (task, N): success, mean sim s, collisions/ep, stall events/ep, wall s/ep")
    for (task, n), rs in agg.items():
        print(f"{task:10s} {n:2d}  {np.mean([r['success'] for r in rs]):.2f}  "
              f"{np.mean([r['sim_s'] for r in rs]):6.1f}  {np.mean([r['collisions'] for r in rs]):6.1f}  "
              f"{np.mean([r['stall_events'] for r in rs]):5.1f}  {np.mean([r['run_s'] + r['gen_s'] for r in rs]):6.1f}")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
