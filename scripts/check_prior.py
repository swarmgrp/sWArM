"""Offline check before step 2: neighbour position error at 0.53/1/2 s of (a) constant velocity and (b) the
geometric plan prior (data.plan_prior), on the validation episodes, all windows and event windows."""
import sys
import numpy as np
from swarm_sim.baselines import rollout_chunk, rollout_twist
from swarm_wam.data import CHUNK, HOR, K, R_COMM, Episodes, plan_prior, sample, to_ego
from swarm_wam.train import split

eps = Episodes(sys.argv[1:])
val = split(eps)
idx = eps.index(stride=4); idx = idx[val[idx[:, 0]]]
rng = np.random.default_rng(0)
pick = idx[rng.choice(len(idx), min(6000, len(idx)), replace=False)]
E = {k: [] for k in ("cv", "prior", "anch", "blend")}; ev = []
H = np.array(HOR)
for e, t, i in pick:
    meta, a = eps.eps[e]; pose, vel = a["pose"], a["vel"]
    it = sample(eps, int(e), int(t), int(i), np.random.default_rng(1), train=False)
    P = pose[t, i]
    d = np.linalg.norm(pose[t, :, :2] - P[:2], axis=1); d[i] = np.inf
    nb = [j for j in np.argsort(d) if d[j] < R_COMM][:K]
    for k, j in enumerate(nb):
        ag = 4; tm = t - ag; Pm = pose[tm, j]
        pl = it["nb_plan"][k].reshape(3, 2)
        truth = to_ego(pose[t + H, j, :2], P)
        cv = to_ego(rollout_twist(pose[t, j], vel[t, j], HOR), P)
        pr = plan_prior(pl, Pm, ag, P)
        cur = to_ego(pose[t, j, :2][None], P)[0]
        p0 = plan_prior(pl, Pm, ag, P, H=(0,))[0]
        an = cur + (pr - p0)                                   # plan displacement anchored at the current position
        wgt = np.array([0.75, 0.5, 0.0])[:, None]               # trust cv early, the plan late
        bl = wgt * cv + (1 - wgt) * an
        E["anch"].append(np.linalg.norm(an - truth, axis=1)); E["blend"].append(np.linalg.norm(bl - truth, axis=1))
        E["cv"].append(np.linalg.norm(cv - truth, axis=1)); E["prior"].append(np.linalg.norm(pr - truth, axis=1))
        ev.append(it["event"])
ev = np.array(ev)
for k, v in E.items():
    v = np.array(v)
    print(f"{k:6s} all  0.53/1/2 s: {v.mean(0).round(3)}   event: {v[ev].mean(0).round(3)}")
c = np.array(E["cv"])
for k in ("prior", "anch", "blend"):
    p = np.array(E[k]); print(k, "gain of prior over cv, event windows (1 s, 2 s):", (1 - p[ev].mean(0) / c[ev].mean(0))[1:].round(3), " n =", len(ev), "events", ev.sum())
