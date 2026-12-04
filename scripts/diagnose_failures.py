"""Why do a policy's test episodes fail? Re-runs a balanced sample of the
FAILED test episodes of runs/<run>/test.jsonl with the same policy, records them and classifies every robot
that has not completed its part when time runs out:
  deadlock    stuck (moved < 0.5 m in the last 10 s) with another stuck, unfinished robot within 1.0 m
  crowd       stuck with any robot within 0.8 m (the other one is finished or still moving)
  wall        stuck, a wall/obstacle within 0.35 m (ring) and no robot within 0.8 m
  stopped     stuck in open space (policy just does not move)
  dither      moved > 1.5 m of path in the last 10 s but net displacement < 0.5 m
  late        still closing in (goal distance fell > 1 m in the last 10 s): ran out of time
  wander      moving, not stuck, not closing in
follow is scored separately (leader's waypoint progress and the column criterion).
  python scripts/diagnose_failures.py --run runs/<run> --per-task 20 --shard 0 --shards 2 --out runs/diag_fail/part0.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm_sim.core import DT  # noqa: E402
from swarm_sim.episode import Episode, make_spec  # noqa: E402
from swarm_sim.tasks import GOAL_TOL, SLOT_TOL, Stage  # noqa: E402
from swarm_wam.model import SwarmWAM, SwarmWAMConfig  # noqa: E402
from swarm_wam.policy import SwarmPolicy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/dagger_r2")
ap.add_argument("--per-task", type=int, default=20)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--shards", type=int, default=1)
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = [json.loads(l) for l in open(f"{a.run}/test.jsonl")]
rng = np.random.default_rng(0)
pick = []
for t in sorted({r["task"] for r in rows}):
    f = [r for r in rows if r["task"] == t and not r["success"]]
    pick += [f[k] for k in rng.choice(len(f), min(a.per_task, len(f)), replace=False)]
pick = pick[a.shard::a.shards]

ck = torch.load(f"{a.run}/last.pt", map_location=a.device)
model = SwarmWAM(SwarmWAMConfig(**ck["cfg"])).to(a.device); model.load_state_dict(ck["model"])

GOALS = {}
_anchor = Stage.anchor


def anchor_and_goal(self, pose, clip=5.0):
    g = np.full((self.n, 2), np.nan, np.float32)
    for i in range(self.n):
        if self.t in ("formation", "gather"):
            g[i] = self.slots[self.assign[i]]
        elif self.t == "swap":
            g[i] = self.goals[i]
        elif self.t == "patrol":
            g[i] = self.dep[self.route[i][min(self.wp_k[i], len(self.route[i]) - 1)]]
        elif i == self.leader:
            g[i] = self.dep[self.mis["waypoints"][min(self.wp_k, 1)]]
    GOALS[CUR["ep"].tick] = g
    return _anchor(self, pose, clip)


Stage.anchor = anchor_and_goal
CUR = {}
out = open(a.out, "a")
W = int(round(10 / DT))
for r0 in pick:
    spec = make_spec(r0["seed"], n=r0["n"], task=r0["task"])
    ep = Episode(spec, policy=SwarmPolicy(model, a.device), record=True)
    CUR["ep"] = ep
    GOALS.clear()
    res = ep.run()
    row = dict(seed=r0["seed"], n=r0["n"], task=r0["task"], world=r0["world"], success=res["success"],
               progress=res["progress"], collisions=res["collisions"], stage=res["stage"], robots=[])
    if res["success"]:
        out.write(json.dumps(row) + "\n"); out.flush(); continue
    st = ep.stage
    pose = np.asarray(ep.log["pose"]); T = len(pose)
    p_end = ep.sim.pose[:, :2]
    g_end = GOALS[max(GOALS)]
    t0 = max(T - W, 0)
    disp = np.linalg.norm(pose[-1, :, :2] - pose[t0, :, :2], axis=1)
    path = np.linalg.norm(np.diff(pose[t0:, :, :2], axis=0), axis=2).sum(0)
    ring = ep.sim.ring()
    D = np.linalg.norm(p_end[:, None] - p_end[None], axis=2); np.fill_diagonal(D, np.inf)
    if st.t in ("formation", "gather"):
        unfinished = np.linalg.norm(p_end - st.slots[st.assign], axis=1) >= SLOT_TOL
    elif st.t == "swap":
        unfinished = np.linalg.norm(p_end - st.goals, axis=1) >= GOAL_TOL
    elif st.t == "patrol":
        unfinished = np.array([st.wp_k[i] < len(st.route[i]) for i in range(ep.n)])
    else:
        unfinished = np.zeros(ep.n, bool)
        row["follow"] = dict(leader_wp=int(st.wp_k), leader_disp10=float(disp[st.leader]))
    stuck = disp < 0.5
    gd0 = np.linalg.norm(pose[t0, :, :2] - g_end, axis=1)
    gd1 = np.linalg.norm(p_end - g_end, axis=1)
    for i in np.where(unfinished)[0]:
        others_stuck = [j for j in range(ep.n) if j != i and D[i, j] < 1.0 and stuck[j] and unfinished[j]]
        if stuck[i] and others_stuck:
            c = "deadlock"
        elif stuck[i] and D[i].min() < 0.8:
            c = "crowd"
        elif stuck[i] and ring[i].min() < 0.35:
            c = "wall"
        elif stuck[i] and path[i] > 1.5:
            c = "dither"
        elif stuck[i]:
            c = "stopped"
        elif gd0[i] - gd1[i] > 1.0:
            c = "late"
        else:
            c = "wander"
        row["robots"].append(dict(i=int(i), cause=c, dist_goal=round(float(gd1[i]), 2), disp10=round(float(disp[i]), 2),
                                  path10=round(float(path[i]), 2), nearest=round(float(D[i].min()), 2),
                                  ring_min=round(float(ring[i].min()), 2)))
    out.write(json.dumps(row) + "\n"); out.flush()
    print(row["seed"], row["task"], row["n"], [x["cause"] for x in row["robots"]], flush=True)
