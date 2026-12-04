"""MAPF-World (Yang et al., arXiv 2508.12087) adapted to the sWArM benchmark.

Kept from the paper: an autoregressive action world model on a shared Transformer (d = 160, ~2.7 M parameters)
with an action head ("fast") and a world head ("slow") that predicts the next local observation, including the
neighbours' action intentions; tokens = an 11x11 egocentric cost-to-go map + per-neighbour tokens (relative
position, goal displacement, past 5 actions, action intention); the spatio-agent positional encoding (SAPE)
[r, sin(theta), cos(theta)] -> linear, added to the token embedding; loss L_act + 0.5 L_pred with weight 1.0 on
intention tokens and 0.5 on the other tokens; horizon h = 2 at inference (predicted intentions for two decision
steps, a greedy goal-oriented intention on the third); discrete actions; imitation of an expert.
Adaptations (disclosed): continuous kinematics -> 17 world-frame velocity classes (wait + 8 headings x {0.25,
0.5} m/s) chosen every 8 ticks (0.53 s, sWArM's replanning period) and converted to body twists each tick as for
the expert (diff: turn-then-go); cost-to-go cells of 0.4 m from the static-map geodesic field to the robot's own
target; neighbours = the K <= 6 heard on the radio (5 m, one-tick delay) instead of the 13 in an 11x11 window,
each broadcasting its goal and last five action classes; a 16-beam ring token is added (no camera, as in the
paper); the expert is sWArM's (same 9,882 episodes), not LaCAM*; follow: followers' target = the decentralized
column point (common.FollowChain) at deployment, the expert's trail point in training.

  python -m swarm_wam.baselines.mapf_world --data data/expert ... --out runs/baselines/mapfw
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from swarm_wam.data import K, R_COMM, Episodes

DEC = 8                                                     # decision period (ticks), sWArM's replanning period
W, CELL = 11, 0.4
N_HIST = 5
SPEEDS = (0.25, 0.5)
ACTS = np.concatenate([np.zeros((1, 2))] + [s * np.stack([np.cos(np.arange(8) * np.pi / 4),
                                                         np.sin(np.arange(8) * np.pi / 4)], 1) for s in SPEEDS])
N_ACT = len(ACTS)
OFF = np.stack(np.meshgrid(np.arange(W) - W // 2, np.arange(W) - W // 2, indexing="xy"), -1).reshape(-1, 2) * CELL


def act_class(v):
    v = np.asarray(v, np.float64).reshape(-1, 2)
    sp = np.linalg.norm(v, axis=1)
    c = np.argmin(((v[:, None] - ACTS[None]) ** 2).sum(-1), 1)
    c[sp < 0.08] = 0
    return c


class FieldCache:
    def __init__(self, m, cap=96):
        self.m, self.cap, self.f = m, cap, {}

    def __call__(self, target):
        key = (round(float(target[0]) / 0.2), round(float(target[1]) / 0.2))
        if key not in self.f:
            if len(self.f) >= self.cap:
                self.f.pop(next(iter(self.f)))
            self.f[key] = self.m.distance_field(np.asarray(target, float))
        return self.f[key]


def c2g_patch(m, D, p):
    """11x11 world-aligned cost-to-go tokens around p: [(Dc - D) / 2 m clipped, obstacle, no-goal] -> [121, 3]."""
    out = np.zeros((W * W, 3), np.float32)
    if D is None:
        out[:, 2] = 1.0
        return out
    pts = p[None] + OFF
    rc = m.cell(pts)
    H, Wd = D.shape
    ok = (rc[:, 0] >= 0) & (rc[:, 0] < H) & (rc[:, 1] >= 0) & (rc[:, 1] < Wd)
    vals = np.full(len(pts), np.inf)
    vals[ok] = D[rc[ok, 0], rc[ok, 1]]
    c = vals[W * W // 2]
    if not np.isfinite(c):
        fin = vals[np.isfinite(vals)]
        c = fin.min() if len(fin) else 0.0
    fin = np.isfinite(vals)
    out[fin, 0] = np.clip((c - vals[fin]) / 2.0, -1.5, 1.5)
    out[~fin, 1] = 1.0
    return out


def sape_in(xy, scale=5.0):
    xy = np.asarray(xy, np.float32)
    r = np.linalg.norm(xy, axis=-1, keepdims=True)
    th = np.arctan2(xy[..., 1:2], xy[..., 0:1])
    return np.concatenate([r / scale, np.sin(th), np.cos(th)], -1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ model
class MAPFWorld(nn.Module):
    def __init__(self, d=160, layers=8, heads=8, drop=0.1):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, drop=drop)
        self.sape = nn.Linear(3, d)
        self.c2g = nn.Linear(3, d)
        self.selfp = nn.Linear(16 + 1, d)
        self.act_emb = nn.Embedding(N_ACT + 1, d)                    # +1: unknown
        self.tok_type = nn.Embedding(6, d)                               # c2g, self, rel, goal, hist, intention
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head_act = nn.Linear(d, N_ACT)
        self.head_c2g = nn.Linear(d, 1)
        self.head_int = nn.Linear(d, N_ACT)

    def forward(self, b):
        B = b["c2g"].shape[0]
        T = self.tok_type.weight
        x_c = self.c2g(b["c2g"]) + self.sape(b["c2g_pos"]) + T[0]                                   # [B, 121, d]
        x_s = (self.selfp(torch.cat([b["ring"], b["has_goal"][:, None]], -1)) + self.sape(b["goal_sape"])
               + self.act_emb(b["hist"]).mean(1) + T[1])[:, None]                                    # [B, 1, d]
        x_r = self.sape(b["nb_rel"]) + T[2]                                                          # [B, K, d]
        x_g = self.sape(b["nb_goal"]) * b["nb_has_goal"][..., None] + T[3]
        x_h = self.act_emb(b["nb_hist"]).mean(2) + T[4]
        x_i = self.act_emb(b["nb_int"]) + self.sape(b["nb_rel"]) + T[5]
        x = torch.cat([self.cls.expand(B, -1, -1), x_c, x_s, x_r, x_g, x_h, x_i], 1)
        pres = b["nb_present"]
        pad = torch.cat([torch.zeros(B, 1 + W * W + 1, dtype=torch.bool, device=x.device)] + [~pres] * 4, 1)
        h = self.norm(self.enc(x, src_key_padding_mask=pad))
        k0 = 1 + W * W + 1
        return dict(act=self.head_act(h[:, 0]), c2g=self.head_c2g(h[:, 1:1 + W * W])[..., 0],
                    nb_int=self.head_int(h[:, k0 + 3 * K:k0 + 4 * K]))

    def loss(self, b):
        o = self(b)
        l_act = F.cross_entropy(o["act"].float(), b["y_act"])
        m = b["nb_present"]
        l_int = F.cross_entropy(o["nb_int"][m].float(), b["y_nb_int"][m]) if m.any() else o["act"].sum() * 0
        l_c2g = F.mse_loss(o["c2g"].float(), b["y_c2g"])
        loss = l_act + 0.5 * (1.0 * l_int + 0.5 * l_c2g)
        acc = (o["act"].argmax(-1) == b["y_act"]).float().mean()
        return loss, dict(act=l_act.item(), int=l_int.item(), c2g=l_c2g.item(), acc=acc.item())


# ------------------------------------------------------------------------------------------------ observation
def robot_obs(m, D, p, has_goal, target, ring, hist, nbrs):
    """nbrs: [(rel world xy (2), goal displacement from me (2) or None, hist5 ints, intention int)]."""
    o = dict(c2g=c2g_patch(m, D if has_goal else None, p), c2g_pos=sape_in(OFF),
             ring=np.asarray(ring, np.float32) / 6.0, has_goal=np.float32(has_goal),
             goal_sape=sape_in(np.clip(target - p, -5, 5) if has_goal else np.zeros(2)),
             hist=np.asarray(hist, np.int64))
    rel = np.zeros((K, 3), np.float32); gl = np.zeros((K, 3), np.float32); hg = np.zeros(K, np.float32)
    nh = np.full((K, N_HIST), N_ACT, np.int64); ni = np.full(K, N_ACT, np.int64); pr = np.zeros(K, bool)
    for k, (r, g, h, it) in enumerate(nbrs[:K]):
        rel[k] = sape_in(r); pr[k] = True
        if g is not None:
            gl[k] = sape_in(np.clip(g, -5, 5)); hg[k] = 1.0
        nh[k] = h; ni[k] = it
    o.update(nb_rel=rel, nb_goal=gl, nb_has_goal=hg, nb_hist=nh, nb_int=ni, nb_present=pr)
    return o


def collate(obs):
    return {k: torch.from_numpy(np.stack([o[k] for o in obs])) for k in obs[0]}


# ------------------------------------------------------------------------------------------------ training data
def disp_class(pose, t, i, T):
    t2 = min(t + DEC, T - 1)
    return int(act_class((pose[t2, i, :2] - pose[t, i, :2]) / max((t2 - t) / 15.0, 1e-3))[0])


def label_class(a, t, i):
    """Own action label: the expert's motion over the next decision period (displacement when the expert drove,
    otherwise the expert's commands rotated to the world frame and averaged)."""
    pose = a["pose"]; T = len(pose)
    if not a["policy"][t:t + DEC, i].any() and t + DEC < T:
        return disp_class(pose, t, i, T)
    cmd = a["cmd_expert"][t:t + DEC, i]
    yaw = pose[t:t + DEC, i, 2]
    v = np.stack([np.cos(yaw) * cmd[:, 0] - np.sin(yaw) * cmd[:, 1], np.sin(yaw) * cmd[:, 0] + np.cos(yaw) * cmd[:, 1]], 1)
    return int(act_class(v.mean(0))[0])


def hist_classes(pose, t, i):
    T = len(pose)
    out = []
    for k in range(N_HIST, 0, -1):
        t0 = t - k * DEC
        out.append(disp_class(pose, t0, i, T) if t0 >= 0 else N_ACT)
    return out


class Batches(Dataset):
    """Episode-blocked batches (the geodesic fields of an episode are reused across its ticks)."""

    def __init__(self, eps, n_batches, n_eps=6, n_ticks=6, seed=0):
        self.eps, self.nb, self.ne, self.nt, self.seed = eps, n_batches, n_eps, n_ticks, seed
        self.maps = {}

    def __len__(self):
        return self.nb

    def _map(self, meta):
        from swarm_sim.episode import get_map
        key = (meta["spec"]["world"], json.dumps(meta["spec"]["deposits"]))
        if key not in self.maps:
            if len(self.maps) > 32:
                self.maps.clear()
            deps = [(x, y, h, tuple(c)) for x, y, h, c in meta["spec"]["deposits"]]
            self.maps[key] = get_map(meta["spec"]["world"]).with_deposits(deps)
        return self.maps[key]

    def __getitem__(self, bi):
        rng = np.random.default_rng((self.seed, bi))
        obs, ya, yi, yc = [], [], [], []
        for e in rng.integers(0, len(self.eps.eps), self.ne):
            meta, a = self.eps.eps[int(e)]
            m = self._map(meta)
            fc = FieldCache(m)
            pose, tgt, ring = a["pose"], a["target"], None
            T, n = pose.shape[:2]
            if T < 2 * DEC + 3:
                continue
            for t in rng.integers(2, T - 2 * DEC - 1, self.nt):
                t = int(t)
                rings = self._rings(meta, pose[t])
                for i in range(n):
                    p = pose[t, i, :2]
                    has = bool(np.isfinite(tgt[t, i]).all())
                    D = fc(tgt[t, i]) if has else None
                    d = np.linalg.norm(pose[t - 1, :, :2] - pose[t - 1, i, :2], axis=1); d[i] = np.inf
                    nbrs, ids = [], []
                    for j in np.argsort(d)[:K]:
                        if d[j] >= R_COMM:
                            break
                        true_int = disp_class(pose, t, int(j), T)
                        greedy = int(act_class(np.clip(tgt[t, j] - pose[t, j, :2], -0.5, 0.5))[0])
                        it = true_int if rng.random() < 0.5 else greedy
                        nbrs.append((pose[t - 1, j, :2] - p, tgt[t, j] - p, hist_classes(pose, t, int(j)), it)); ids.append(int(j))
                    o = robot_obs(m, D, p, has, tgt[t, i], rings[i], hist_classes(pose, t, i), nbrs)
                    obs.append(o)
                    ya.append(label_class(a, t, i))
                    yint = np.zeros(K, np.int64)
                    for k, j in enumerate(ids):
                        yint[k] = disp_class(pose, t + DEC, j, T)
                    yi.append(yint)
                    p2 = pose[t + DEC, i, :2]
                    D2 = fc(tgt[t + DEC, i]) if np.isfinite(tgt[t + DEC, i]).all() else None
                    yc.append(c2g_patch(m, D2, p2)[:, 0])
        b = collate(obs)
        b["y_act"] = torch.tensor(ya); b["y_nb_int"] = torch.from_numpy(np.stack(yi)); b["y_c2g"] = torch.from_numpy(np.stack(yc))
        return b

    def _rings(self, meta, P):
        from swarm_sim.core import World
        from swarm_sim.episode import get_map
        key = ("w", meta["spec"]["world"], json.dumps(meta["spec"]["deposits"]))
        if key not in self.maps:
            deps = [(x, y, h, tuple(c)) for x, y, h, c in meta["spec"]["deposits"]]
            self.maps[key] = World(get_map(meta["spec"]["world"]).world, len(P), ["omni"] * len(P), deps, seed=0)
        w = self.maps[key]
        if w.n != len(P):
            deps = [(x, y, h, tuple(c)) for x, y, h, c in meta["spec"]["deposits"]]
            w = self.maps[key] = World(get_map(meta["spec"]["world"]).world, len(P), ["omni"] * len(P), deps, seed=0)
        w.pose[:] = P
        return w.ring()


# ------------------------------------------------------------------------------------------------ policy
class MAPFWorldPolicy:
    def __init__(self, model, device="cpu", horizon=2):
        self.model, self.device, self.h = model.eval(), device, horizon

    @classmethod
    def load(cls, ckpt, device="cpu"):
        ck = torch.load(ckpt, map_location=device)
        m = MAPFWorld(**ck["cfg"]).to(device)
        m.load_state_dict(ck["model"])
        return cls(m, device)

    def reset(self, ep):
        from swarm_wam.baselines.common import FollowChain, Radio, leader_of
        n = self.n = ep.n
        self.radio = Radio(n)
        self.fc = FieldCache(ep.m)
        self.chain = FollowChain(n, leader_of(ep)) if leader_of(ep) is not None else None
        self.stage_id = id(ep.stage)
        self.diff = [d == "diff" for d in ep.spec["drives"]]
        self.vel = np.zeros((n, 2))
        self.hist = [[N_ACT] * N_HIST for _ in range(n)]
        self.pos_dec = None
        self.pred_int = [dict() for _ in range(n)]                  # receiver -> sender -> predicted next intention
        self.cycle = 0

    @torch.no_grad()
    def command(self, ep, tick):
        from swarm_wam.baselines.common import FollowChain, decentral_targets, leader_of, world_vel
        if id(ep.stage) != self.stage_id:
            self.stage_id = id(ep.stage)
            self.chain = FollowChain(self.n, leader_of(ep)) if leader_of(ep) is not None else None
        pose = ep.sim.pose.copy()
        n = self.n
        inbox = [self.radio.inbox(i) for i in range(n)]
        ranks = [{j: b.get("rank", np.inf) for j, _, _, b in inbox[i]} for i in range(n)]
        tg, has = decentral_targets(ep, pose, inbox, self.chain, ranks)
        if tick % DEC == 0:
            if self.pos_dec is not None:                            # own executed class over the last period
                for i in range(n):
                    self.hist[i] = self.hist[i][1:] + [int(act_class((pose[i, :2] - self.pos_dec[i]) / (DEC / 15.0))[0])]
            self.pos_dec = pose[:, :2].copy()
            rings = ep.sim.ring()
            obs, ids_all = [], []
            for i in range(n):
                nbrs, ids = [], []
                for j, q, vq, b in inbox[i]:
                    if self.cycle % (self.h + 1) < self.h and j in self.pred_int[i]:
                        it = self.pred_int[i][j]
                    else:
                        g = b.get("target")
                        it = int(act_class(np.clip(g - q[:2], -0.5, 0.5))[0]) if g is not None else b.get("hist", [N_ACT])[-1]
                    g = b.get("target")
                    nbrs.append((q[:2] - pose[i, :2], (g - pose[i, :2]) if g is not None else None,
                                 b.get("hist", [N_ACT] * N_HIST), it))
                    ids.append(j)
                obs.append(robot_obs(ep.m, self.fc(tg[i]) if has[i] else None, pose[i, :2], has[i], tg[i], rings[i],
                                     self.hist[i], nbrs))
                ids_all.append(ids)
            b = {k: v.to(self.device) for k, v in collate(obs).items()}
            o = self.model(b)
            cls = o["act"].argmax(-1).cpu().numpy()
            nxt = o["nb_int"].argmax(-1).cpu().numpy()
            for i in range(n):
                self.vel[i] = ACTS[cls[i]]
                self.pred_int[i] = {j: int(nxt[i, k]) for k, j in enumerate(ids_all[i])}
            self.cycle += 1
        out = np.zeros((n, 3), np.float32)
        from swarm_wam.baselines.common import to_body
        for i in range(n):
            v = self.vel[i].copy()
            d = tg[i] - pose[i, :2]
            if has[i] and np.linalg.norm(d) < 0.3:                  # arrived: the class grid cannot hold a point
                v = d / 0.6 if np.linalg.norm(d) > 0.06 else np.zeros(2)
            out[i] = to_body(pose[i], v, self.diff[i])
        bc = [dict(target=tg[i].copy() if has[i] else None, hist=list(self.hist[i]),
                   rank=float(self.chain.rank[i]) if self.chain is not None else np.inf) for i in range(n)]
        self.radio.post(pose, world_vel(pose, ep.sim.vel), bc)
        return out


# ------------------------------------------------------------------------------------------------ training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-eps", type=int, default=6)
    ap.add_argument("--n-ticks", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-eps", type=int, default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    eps = Episodes(a.data, max_eps=a.max_eps)
    print(f"episodes {len(eps.eps)}", flush=True)
    ds = Batches(eps, a.steps, a.n_eps, a.n_ticks, a.seed)
    dl = DataLoader(ds, batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=2 if a.workers else None)
    model = MAPFWorld().to(dev)
    print("params %.2f M" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1.0))))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(dict(args=vars(a), model=model.cfg), indent=1))
    log = open(out / "log.jsonl", "a")
    t0 = time.time(); nrob = 0
    model.train()
    for step, b in enumerate(dl):
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = model.loss(b)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        nrob += len(b["y_act"])
        if step % 100 == 0:
            rec = dict(step=step, loss=round(loss.item(), 4), gn=round(gn.item(), 3), robots=nrob,
                       s_per_step=round((time.time() - t0) / (step + 1), 3), **{k: round(v, 4) for k, v in parts.items()})
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if (step + 1) % 5000 == 0 or step + 1 == a.steps:
            torch.save(dict(model=model.state_dict(), cfg=model.cfg, step=step + 1, robots=nrob), out / "last.pt")


if __name__ == "__main__":
    main()
