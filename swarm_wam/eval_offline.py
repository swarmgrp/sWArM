"""Offline criteria on validation episodes (no simulator):
  C1  neighbour position error at 1 s and 2 s of the dynamics query (given the executed chunk) vs constant
      velocity (= zero residual), on event windows and on all windows; and the same with messages zeroed;
  C2  stall prediction: AUROC and expected calibration error of the risk head, on expert- and policy-driven windows.
  python -m swarm_wam.eval_offline --ckpt runs/bc_full/last.pt --data data/expert --out runs/bc_full/offline.json
"""
import argparse
import json

import numpy as np
import torch

from swarm_wam.data import collate, render_inputs, sample


def auroc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, float)
    if y.all() or (~y).all():
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def ece(y, p, bins=10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (p >= lo) & (p < lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


@torch.no_grad()
def offline_eval(model, eps, idx, bank, dev, n=2048, bs=256, use_plan=True, use_camera=True, use_ring=True, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    pick = idx[rng.choice(len(idx), min(n, len(idx)), replace=False)]
    errs = {k: [] for k in ("model", "model_nomsg", "cv")}
    ev, pol, ys, ps = [], [], [], []
    for s in range(0, len(pick), bs):
        items = [sample(eps, int(e), int(t), int(i), np.random.default_rng((seed, s, k)), train=False, use_plan=use_plan)
                 for k, (e, t, i) in enumerate(pick[s:s + bs])]
        b = render_inputs(collate(items, bank), bank, dev, use_camera, use_ring)
        f, risk = model.imagine(b, b["actions_exec"])
        b0 = dict(b, nb_present=torch.zeros_like(b["nb_present"]))
        f0, _ = model.imagine(b0, b["actions_exec"])
        tgt, m = b["f_res"][:, 1:], b["nb_present"]
        for key, pred in (("model", f[:, 1:]), ("model_nomsg", f0[:, 1:]), ("cv", torch.zeros_like(tgt))):
            e = (pred - tgt).norm(dim=-1)                                     # [B, K, 3]
            errs[key].append(torch.where(m[..., None], e, torch.nan).cpu().numpy())
        ev.append(b["event"].cpu().numpy())
        pol.append(~b["exec_ok"].cpu().numpy())
        _, r_pol, _ = model.act(b)
        ys.append(b["risk"][:, 0].cpu().numpy()); ps.append(r_pol[:, 0].float().cpu().numpy())
    ev, pol = np.concatenate(ev), np.concatenate(pol)
    res = {}
    for key, v in errs.items():
        v = np.concatenate(v)                                                 # [N, K, 3]
        for name, msk in (("all", np.ones(len(v), bool)), ("event", ev)):
            res[f"{key}_{name}_1s"] = float(np.nanmean(v[msk][..., 1]))
            res[f"{key}_{name}_2s"] = float(np.nanmean(v[msk][..., 2]))
    for name in ("all", "event"):
        for h in ("1s", "2s"):
            res[f"C1_gain_{name}_{h}"] = 1 - res[f"model_{name}_{h}"] / res[f"cv_{name}_{h}"]
            res[f"C1_gain_nomsg_{name}_{h}"] = 1 - res[f"model_nomsg_{name}_{h}"] / res[f"cv_{name}_{h}"]
    y, p = np.concatenate(ys) > 0.5, np.concatenate(ps)
    for name, msk in (("expert", ~pol), ("policy", pol), ("all", np.ones(len(y), bool))):
        res[f"C2_auroc_{name}"] = auroc(y[msk], p[msk]) if msk.any() else float("nan")
        res[f"C2_ece_{name}"] = ece(y[msk], p[msk]) if msk.any() else float("nan")
        res[f"stall_rate_{name}"] = float(y[msk].mean()) if msk.any() else float("nan")
    res["n"] = int(len(pick))
    return res


def main():
    from swarm_sim.episode import get_map
    from swarm_sim.render_torch import WorldBank
    from swarm_sim.worlds import WORLDS
    from swarm_wam.data import Episodes
    from swarm_wam.model import SwarmWAM, SwarmWAMConfig
    from swarm_wam.train import split
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location=dev)
    model = SwarmWAM(SwarmWAMConfig(**ck["cfg"])).to(dev)
    model.load_state_dict(ck["model"])
    eps = Episodes(a.data, route=model.cfg.use_route)
    is_val = split(eps)
    idx = eps.index(stride=4)
    idx = idx[is_val[idx[:, 0]]]
    bank = WorldBank({w: get_map(w) for w in WORLDS}, dev)
    res = offline_eval(model, eps, idx, bank, dev, n=a.n)
    print(json.dumps(res, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
