"""Honest C1 prior check in closed loop: run validation episodes with a trained policy, snapshot the messages
the robots ACTUALLY broadcast (intended chunks, re-planned every 8 ticks) and compare, for every receiver and
neighbour in radio range, the anchored plan prior and constant velocity against where the neighbour really was.
  python scripts/check_prior_closed.py runs/<run>/last.pt [n_episodes]"""
import sys
import numpy as np
import torch
from swarm_sim.baselines import rollout_twist
from swarm_sim.episode import Episode, make_spec
from swarm_wam.data import HOR, K, R_COMM, plan_prior, to_ego
from swarm_wam.evaluate import seed_set
from swarm_wam.model import SwarmWAM, SwarmWAMConfig
from swarm_wam.policy import SwarmPolicy

dev = "cpu"
ck = torch.load(sys.argv[1], map_location=dev)
model = SwarmWAM(SwarmWAMConfig(**ck["cfg"])).to(dev); model.load_state_dict(ck["model"])
nep = int(sys.argv[2]) if len(sys.argv) > 2 else 24
H = np.array(HOR)
err = {k: [] for k in ("cv", "anch")}
for seed, n, task in seed_set("val")[:nep]:
    pol = SwarmPolicy(model, dev)
    ep = Episode(make_spec(seed, n=n, task=task), policy=pol, record=True)
    snaps = {}
    cmd0 = pol.command
    def cmd(e, tick):
        out = cmd0(e, tick)
        if tick % 4 == 2:                                     # ages 1..8 all occur
            snaps[tick] = (e.sim.pose.copy(), e.sim.vel.copy(), dict(pol.msgs))
        return out
    pol.command = cmd
    r = ep.run()
    pose = np.asarray(ep.log["pose"])
    T = len(pose)
    for t, (P_all, V_all, msgs) in snaps.items():
        if t + H[-1] >= T:
            continue
        for i in range(n):
            d = np.linalg.norm(P_all[:, :2] - P_all[i, :2], axis=1); d[i] = np.inf
            for j in [j for j in np.argsort(d) if d[j] < R_COMM][:K]:
                if j not in msgs:
                    continue
                ts, Pm, pl, ph = msgs[j]
                ag = t - ts + 1
                if ag < 0:
                    continue
                Pi = P_all[i]
                truth = to_ego(pose[t + H, j, :2], Pi)
                cv = to_ego(rollout_twist(P_all[j], V_all[j], HOR), Pi)
                cur = to_ego(P_all[j, :2][None], Pi)[0]
                an = cur + plan_prior(pl, Pm, ag, Pi) - plan_prior(pl, Pm, ag, Pi, H=(0,))[0]
                err["cv"].append(np.linalg.norm(cv - truth, axis=1)); err["anch"].append(np.linalg.norm(an - truth, axis=1))
    print(seed, n, task, r["success"], len(err["cv"]), flush=True)
c, a = np.array(err["cv"]), np.array(err["anch"])
print("cv   0.53/1/2 s", c.mean(0).round(3)); print("anch 0.53/1/2 s", a.mean(0).round(3))
print("gain of anchored prior over cv (0.53, 1, 2 s):", (1 - a.mean(0) / c.mean(0)).round(3), "pairs", len(c))
