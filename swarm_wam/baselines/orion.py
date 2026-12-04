"""ORION (Zhang et al., RA-L 2026, arXiv 2601.01155) adapted to the sWArM benchmark.

Kept from the paper: a waypoint graph sampled from free space; per-node attributes (visited, occupancy, target
flag, navigation guidepost = shortest path to the robot's target, cooperation guidepost = teammates' next
waypoints); a graph-attention encoder (attention masked to graph neighbours); an option-critic policy with two
high-level options, self-directed navigation and cooperative assistance, a finite-state mask that forbids
self-directed navigation after arrival, a learned termination beta(s, z_prev) = sigmoid(MLP(h + e(z_prev))),
and a pointer-network low-level policy over the neighbouring waypoints (or stay); soft actor-critic losses with
temperature alpha, a centralized privileged critic with attention over the other agents (MAAC-style, training
only), and the termination loss with the option advantage. Low-level motion: go to the chosen waypoint.
Adaptations (disclosed): the map is known (prior map = current map, so one encoder instead of two and no frontier
utilities); waypoints on a 0.8 m lattice and a local subgraph of the 64 nearest nodes (the maps are 6-67 m, not
160 m); decisions every 16 ticks (1.07 s); observation sharing only over the radio (K <= 6 within 5 m) instead of
perfect global communication; the robot's target is its own goal (or the decentralized column point for
followers, common.FollowChain); waypoint tracking by a proportional controller with the expert's drive
conversion, without collision avoidance (as the original low-level); rewards and budget as for graph MAPPO
(rl_env.py, 14.1 M team ticks).

  python -m swarm_wam.baselines.orion --out runs/baselines/orion
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from swarm_sim.core import RADIUS

R_DEC = 16
LAT = 0.8
L = 64
NA = 9                     # stay + up to 8 lattice neighbours
NF = 9
VMAX = 0.5


# ------------------------------------------------------------------------------------------------ waypoint graph
class WaypointGraph:
    def __init__(self, m):
        step = int(round(LAT / 0.2))
        ok = m.free & (m.clear >= RADIUS + 0.12)
        rr, cc = np.where(ok)
        sel = (rr % step == step // 2) & (cc % step == step // 2)
        self.rc = np.stack([rr[sel], cc[sel]], 1)
        self.xy = m.xy(self.rc)
        n = len(self.xy)
        key = {(r // step, c // step): k for k, (r, c) in enumerate(self.rc)}
        nb = np.full((n, 8), -1, np.int64)
        offs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        for k, (r, c) in enumerate(self.rc):
            for q, (dr, dc) in enumerate(offs):
                j = key.get((r // step + dr, c // step + dc))
                if j is None:
                    continue
                seg = self.xy[k] + np.linspace(0, 1, 6)[:, None] * (self.xy[j] - self.xy[k])
                if (m.clearance(seg) >= RADIUS + 0.05).all():
                    nb[k, q] = j
        self.nb = nb
        self.m = m

    def nearest(self, p):
        return int(np.argmin(((self.xy - p) ** 2).sum(1)))

    def local(self, p):
        d = ((self.xy - p) ** 2).sum(1)
        return np.argsort(d)[:L]


# ------------------------------------------------------------------------------------------------ observation
def robot_obs(G, D, p, yaw, tgt, has, visited, mates, mate_next, arrived):
    """Local subgraph features for one robot. -> dict(feat [L, NF], adj [L, 8] (local idx, -1), cur, amask [NA],
    cand [NA] (global node ids, -1), ...)."""
    ids = G.local(p)
    pos = {int(g): k for k, g in enumerate(ids)}
    cur_g = G.nearest(p)
    cur = pos.get(cur_g, 0)
    c, s = np.cos(yaw), np.sin(yaw)
    d = G.xy[ids] - p
    feat = np.zeros((L, NF), np.float32)          # small maps have < L nodes: rows >= len(ids) are padding
    nn_ = len(ids)
    feat[:nn_, 0] = (c * d[:, 0] + s * d[:, 1]) / 4.0
    feat[:nn_, 1] = (-s * d[:, 0] + c * d[:, 1]) / 4.0
    if has and D is not None:
        rc = G.rc[ids]
        v = D[rc[:, 0], rc[:, 1]]
        d0 = D[G.rc[cur_g][0], G.rc[cur_g][1]]
        fin = np.isfinite(v) & np.isfinite(d0)
        feat[:nn_][fin, 2] = np.clip((v[fin] - d0) / 4.0, -2, 2)
        feat[:nn_][~fin, 2] = 2.0
        # navigation guidepost: steepest descent chain from the current node
        g = cur_g
        for _ in range(8):
            nbs = [j for j in G.nb[g] if j >= 0]
            if not nbs:
                break
            vals = [D[G.rc[j][0], G.rc[j][1]] for j in nbs]
            j = nbs[int(np.argmin(vals))]
            if not (min(vals) < D[G.rc[g][0], G.rc[g][1]]):
                break
            g = j
            if g in pos:
                feat[pos[g], 3] = 1.0
        tn = G.nearest(tgt)
        if tn in pos:
            feat[pos[tn], 4] = 1.0
    for g in visited:
        if g in pos:
            feat[pos[g], 5] = 1.0
    for q in mates:
        k = int(np.argmin(((G.xy[ids] - q) ** 2).sum(1)))
        if np.linalg.norm(G.xy[ids[k]] - q) < 0.6:
            feat[k, 6] = 1.0
    for g in mate_next:
        if g in pos:
            feat[pos[g], 7] = 1.0
    feat[cur, 8] = 1.0
    adj = np.full((L, 8), -1, np.int64)
    for k, g in enumerate(ids):
        for q, j in enumerate(G.nb[g]):
            if j >= 0 and int(j) in pos:
                adj[k, q] = pos[int(j)]
    cand = np.full(NA, -1, np.int64); amask = np.zeros(NA, bool)
    cand[0] = cur_g; amask[0] = True
    for q, j in enumerate(G.nb[cur_g]):
        if j >= 0 and int(j) in pos:
            cand[1 + q] = j; amask[1 + q] = True
    cand_loc = np.array([pos.get(int(g), 0) if g >= 0 else 0 for g in cand], np.int64)
    return dict(feat=feat, adj=adj, cur=np.int64(cur), amask=amask, cand=cand, cand_loc=cand_loc,
                omask=np.array([not arrived, True]), has=np.float32(has))


def stack(obs):
    return {k: torch.from_numpy(np.stack([o[k] for o in obs])) for k in ("feat", "adj", "cur", "amask", "cand_loc", "omask")}


# ------------------------------------------------------------------------------------------------ networks
class GAT(nn.Module):
    def __init__(self, d=128, layers=3, heads=4):
        super().__init__()
        self.inp = nn.Linear(NF, d)
        self.layers = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d)) for _ in range(layers)])
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])

    def forward(self, feat, adj):
        B = feat.shape[0]
        mask = torch.ones(B, L, L, dtype=torch.bool, device=feat.device)          # True = blocked
        bi = torch.arange(B, device=feat.device)[:, None, None].expand(B, L, 8)
        ri = torch.arange(L, device=feat.device)[None, :, None].expand(B, L, 8)
        ok = adj >= 0
        mask[bi[ok], ri[ok], adj[ok]] = False
        mask[:, torch.arange(L), torch.arange(L)] = False
        h = self.inp(feat)
        heads = self.layers[0].num_heads
        m = mask.repeat_interleave(heads, 0)
        for att, ff, ln in zip(self.layers, self.ff, self.ln):
            x = ln(h)
            h = h + att(x, x, x, attn_mask=m, need_weights=False)[0]
            h = h + ff(h)
        return h


class Actor(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.enc = GAT(d)
        self.pool = nn.MultiheadAttention(d, 4, batch_first=True)
        self.z_emb = nn.Embedding(3, d)                                  # 2 options + "none" (start)
        self.opt = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 2))
        self.term = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)

    def state(self, b):
        h = self.enc(b["feat"], b["adj"])
        cur = h[torch.arange(len(h)), b["cur"]]
        pad = (b["adj"] < 0).all(-1) & (b["feat"].abs().sum(-1) == 0)           # padded nodes (small maps)
        s = cur + self.pool(cur[:, None], h, h, key_padding_mask=pad, need_weights=False)[0][:, 0]
        return s, h

    def option_logits(self, s, omask):
        return self.opt(s).masked_fill(~omask, -1e9)

    def beta(self, s, z_prev):
        return torch.sigmoid(self.term(s + self.z_emb(z_prev))[:, 0])

    def action_logits(self, s, h, z, b):
        q = self.q(s + self.z_emb(z))
        kk = self.k(h[torch.arange(len(h))[:, None], b["cand_loc"]])       # [B, NA, d]
        return ((kk * q[:, None]).sum(-1) / kk.shape[-1] ** 0.5).masked_fill(~b["amask"], -1e9)


class Critic(nn.Module):
    """Centralized (training only): own subgraph + attention over every teammate's privileged token."""

    def __init__(self, d=128):
        super().__init__()
        self.enc = GAT(d, 2)
        self.team = nn.Linear(7, d)
        self.att = nn.MultiheadAttention(d, 4, batch_first=True)
        # Q(s, z, a) is read at each candidate node's embedding (like the actor's pointer): the action slots are
        # world-frame lattice directions while the features are ego-frame, so a fixed per-slot head cannot tell
        # which slot leads where.
        self.out = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 2))

    def forward(self, b):
        h = self.enc(b["feat"], b["adj"])
        B = len(h)
        cur = h[torch.arange(B), b["cur"]]
        t = self.team(b["team"])
        ctx = self.att(cur[:, None], t, t, key_padding_mask=~b["team_ok"], need_weights=False)[0][:, 0]
        hc = h[torch.arange(B)[:, None], b["cand_loc"]]                         # [B, NA, d]
        x = torch.cat([cur[:, None].expand(-1, NA, -1), ctx[:, None].expand(-1, NA, -1), hc], -1)
        return self.out(x).permute(0, 2, 1)                                     # [B, 2, NA]


# ------------------------------------------------------------------------------------------------ shared decision logic
class Brain:
    """Per-episode decentralized bookkeeping used both in training (inside the env worker) and in deployment."""

    def __init__(self, ep, graphs):
        from swarm_wam.baselines.common import FollowChain, Radio, leader_of
        key = (ep.spec["world"], json.dumps(ep.spec["deposits"]))
        if key not in graphs:
            if len(graphs) > 16:
                graphs.clear()
            graphs[key] = WaypointGraph(ep.m)
        self.G = graphs[key]
        n = self.n = ep.n
        self.radio = Radio(n)
        self.chain = FollowChain(n, leader_of(ep)) if leader_of(ep) is not None else None
        self.stage_id = id(ep.stage)
        self.visited = [set() for _ in range(n)]
        self.z = np.full(n, 2, np.int64)
        self.next_node = np.array([self.G.nearest(p) for p in ep.sim.pose[:, :2]])
        self.fields = {}
        self.diff = [d == "diff" for d in ep.spec["drives"]]
        self.goal_xy = ep.sim.pose[:, :2].copy()

    def _field(self, t):
        key = (round(float(t[0]) / 0.4), round(float(t[1]) / 0.4))
        if key not in self.fields:
            if len(self.fields) > 64:
                self.fields.clear()
            self.fields[key] = self.G.m.distance_field(np.asarray(t, float))
        return self.fields[key]

    def observe(self, ep):
        from swarm_wam.baselines.common import FollowChain, decentral_targets, leader_of
        if id(ep.stage) != self.stage_id:
            self.stage_id = id(ep.stage)
            self.chain = FollowChain(self.n, leader_of(ep)) if leader_of(ep) is not None else None
            self.visited = [set() for _ in range(self.n)]
        pose = ep.sim.pose.copy()
        inbox = [self.radio.inbox(i) for i in range(self.n)]
        ranks = [{j: b.get("rank", np.inf) for j, _, _, b in inbox[i]} for i in range(self.n)]
        tg, has = decentral_targets(ep, pose, inbox, self.chain, ranks)
        obs = []
        for i in range(self.n):
            self.visited[i].add(self.G.nearest(pose[i, :2]))
            arrived = bool(has[i] and np.linalg.norm(tg[i] - pose[i, :2]) < (1.2 if self.chain is not None and leader_of(ep) != i else 0.35))
            mates = [q[:2] for _, q, _, _ in inbox[i]]
            mnext = [b.get("next", -1) for _, _, _, b in inbox[i]]
            obs.append(robot_obs(self.G, self._field(tg[i]) if has[i] else None, pose[i, :2], pose[i, 2], tg[i], has[i],
                                 self.visited[i], mates, mnext, arrived))
        self.tg, self.has, self.pose = tg, has, pose
        return obs

    def act(self, ep, cand_nodes):
        """cand_nodes [n] global node ids chosen -> callable per-tick command."""
        from swarm_wam.baselines.common import to_body, world_vel
        self.next_node = np.asarray(cand_nodes)
        goal = self.G.xy[self.next_node].copy()
        stay = self.next_node == np.array([self.G.nearest(p) for p in ep.sim.pose[:, :2]])
        # the robot's own target is a node of its graph (as in ORION): choosing the lattice node nearest to the
        # target (moving there or staying on it) drives to the exact target, otherwise 0.35 m slots are unreachable
        # on a 0.8 m lattice.
        for i in range(self.n):
            if self.has[i] and self.next_node[i] == self.G.nearest(self.tg[i]):
                goal[i] = self.tg[i]; stay[i] = False
        bc = [dict(next=int(self.next_node[i]), rank=float(self.chain.rank[i]) if self.chain is not None else np.inf)
              for i in range(self.n)]
        self.radio.post(ep.sim.pose.copy(), world_vel(ep.sim.pose, ep.sim.vel), bc)
        hold = ep.sim.pose[:, :2].copy()

        def cmd(r):
            P = ep.sim.pose
            out = np.zeros((self.n, 3), np.float32)
            for i in range(self.n):
                g = hold[i] if stay[i] else goal[i]
                d = g - P[i, :2]
                nd = float(np.linalg.norm(d))
                v = d / max(nd, 1e-9) * min(VMAX, nd / 0.6) if nd > 0.05 else np.zeros(2)
                out[i] = to_body(P[i], v, self.diff[i])
            return out
        return cmd


def team_tokens(ep, i_list=None):
    """Privileged critic tokens: every robot relative to each robot (ego), its expert target and its speed."""
    pose = ep.sim.pose; tg = ep.stage.targets(pose); n = ep.n
    toks = np.zeros((n, 10, 7), np.float32); ok = np.zeros((n, 10), bool)
    for i in range(n):
        c, s = np.cos(pose[i, 2]), np.sin(pose[i, 2])
        for k in range(n):
            d = pose[k, :2] - pose[i, :2]; g = tg[k] - pose[i, :2]
            toks[i, k] = ((c * d[0] + s * d[1]) / 5, (-s * d[0] + c * d[1]) / 5, (c * g[0] + s * g[1]) / 5,
                          (-s * g[0] + c * g[1]) / 5, ep.sim.vel[k, 0] / 0.5, ep.sim.vel[k, 2] / 1.5, float(k == i))
            ok[i, k] = True
    return toks, ok


class Builder:
    needs_camera = False

    def __init__(self):
        self.graphs = {}

    def reset(self, env):
        env.brain = Brain(env.ep, self.graphs)
        return None

    def on_stage(self, env):
        pass

    def obs(self, env):
        obs = env.brain.observe(env.ep)
        toks, ok = team_tokens(env.ep)
        for i, o in enumerate(obs):
            o["team"], o["team_ok"] = toks[i], ok[i]
        return obs

    def command(self, env, act):
        return env.brain.act(env.ep, act)


# ------------------------------------------------------------------------------------------------ deployment
class ORIONPolicy:
    def __init__(self, actor, device="cpu"):
        self.actor, self.device = actor.eval(), device
        self.graphs = {}

    @classmethod
    def load(cls, ckpt, device="cpu"):
        ck = torch.load(ckpt, map_location=device)
        a = Actor().to(device); a.load_state_dict(ck["actor"])
        return cls(a, device)

    def reset(self, ep):
        self.brain = Brain(ep, self.graphs)
        self.cmd = None

    @torch.no_grad()
    def command(self, ep, tick):
        if tick % R_DEC == 0 or self.cmd is None:
            obs = self.brain.observe(ep)
            b = {k: v.to(self.device) for k, v in stack(obs).items()}
            s, h = self.actor.state(b)
            zp = torch.as_tensor(self.brain.z, device=self.device)
            beta = self.actor.beta(s, zp)
            zl = self.actor.option_logits(s, b["omask"])
            znew = zl.argmax(-1)
            keep = (zp < 2) & (beta < 0.5) & b["omask"].gather(1, zp.clamp(max=1)[:, None])[:, 0]
            z = torch.where(keep, zp, znew)
            al = self.actor.action_logits(s, h, z, b)
            a = al.argmax(-1).cpu().numpy()
            self.brain.z = z.cpu().numpy()
            cand = np.array([o["cand"][a[i]] for i, o in enumerate(obs)])
            self.cmd = self.brain.act(ep, cand)
            self.r = 0
        c = self.cmd(self.r)
        self.r += 1
        return c


# ------------------------------------------------------------------------------------------------ training (discrete SAC option-critic)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=14_119_182)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--envs", type=int, default=2)
    ap.add_argument("--buffer", type=int, default=150_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--updates-per-step", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.97)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--xi", type=float, default=0.01, help="termination regularizer")
    ap.add_argument("--warm", type=int, default=5000, help="transitions before learning")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from swarm_wam.baselines.rl_env import VecEnv
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    actor, q1, q2 = Actor().to(dev), Critic().to(dev), Critic().to(dev)
    q1t, q2t = copy.deepcopy(q1), copy.deepcopy(q2)
    oa = torch.optim.Adam(actor.parameters(), lr=a.lr)
    oq = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=a.lr)
    (out / "config.json").write_text(json.dumps(dict(args=vars(a)), indent=1))
    log = open(out / "log.jsonl", "a")
    keys = ("feat", "adj", "cur", "amask", "cand_loc", "omask", "team", "team_ok")
    Bsz = a.buffer
    buf = dict(feat=np.zeros((Bsz, L, NF), np.float16), adj=np.zeros((Bsz, L, 8), np.int8), cur=np.zeros(Bsz, np.int64),
               amask=np.zeros((Bsz, NA), bool), cand_loc=np.zeros((Bsz, NA), np.int64), omask=np.zeros((Bsz, 2), bool),
               team=np.zeros((Bsz, 10, 7), np.float16), team_ok=np.zeros((Bsz, 10), bool))
    nbuf = {k: np.zeros_like(v) for k, v in buf.items()}
    zprev_b = np.zeros(Bsz, np.int64); z_b = np.zeros(Bsz, np.int64); a_b = np.zeros(Bsz, np.int64)
    r_b = np.zeros(Bsz, np.float32); d_b = np.zeros(Bsz, np.float32)
    ptr, size = 0, 0

    def put(o, no, zp, z, ac, r, d):
        nonlocal ptr, size
        for k in keys:
            buf[k][ptr] = o[k]; nbuf[k][ptr] = no[k]
        zprev_b[ptr], z_b[ptr], a_b[ptr], r_b[ptr], d_b[ptr] = zp, z, ac, r, d
        ptr = (ptr + 1) % Bsz; size = min(size + 1, Bsz)

    def tb(src, idx):
        t = {k: torch.from_numpy(src[k][idx]).to(dev) for k in keys}
        t["feat"] = t["feat"].float(); t["team"] = t["team"].float(); t["adj"] = t["adj"].long()
        return t

    venv = VecEnv(a.workers, a.envs, R_DEC, "swarm_wam.baselines.orion.Builder")
    NE = a.workers * a.envs
    obs = venv.obs
    zcur = [np.full(len(o), 2, np.int64) for o in obs]
    ticks, t0, n_upd, eps_done, succ = 0, time.time(), 0, 0, []
    while ticks < a.budget:
        flat = [o for oo in obs for o in oo]
        sizes = [len(oo) for oo in obs]; offs = np.cumsum([0] + sizes)
        with torch.no_grad():
            b = {k: v.to(dev) for k, v in stack(flat).items()}
            s, h = actor.state(b)
            zp = torch.as_tensor(np.concatenate(zcur), device=dev)
            beta = actor.beta(s, zp)
            zl = actor.option_logits(s, b["omask"])
            znew = torch.distributions.Categorical(logits=zl).sample()
            cont = (zp < 2) & (torch.rand_like(beta) > beta) & b["omask"].gather(1, zp.clamp(max=1)[:, None])[:, 0]
            z = torch.where(cont, zp, znew)
            al = actor.action_logits(s, h, z, b)
            ac = torch.distributions.Categorical(logits=al).sample()
        z_np, a_np, zp_np = z.cpu().numpy(), ac.cpu().numpy(), zp.cpu().numpy()
        cands = [np.array([flat[offs[e] + i]["cand"][a_np[offs[e] + i]] for i in range(sizes[e])]) for e in range(NE)]
        res = venv.step(cands)
        new_obs = []
        for e, (ob, rew, done, info) in enumerate(res):
            nxt = ob if not done else (info["final_value_obs"] if info.get("final_value_obs") is not None else None)
            for i in range(sizes[e]):
                o = flat[offs[e] + i]
                no = nxt[i] if nxt is not None else o
                put(o, no, zp_np[offs[e] + i], z_np[offs[e] + i], a_np[offs[e] + i], rew[i],
                    1.0 if (done and not info["timeout"]) else 0.0)
            ticks += info["dt"]
            if done:
                eps_done += 1; succ.append(info["success"])
                zcur[e] = np.full(len(ob), 2, np.int64)
            else:
                zcur[e] = z_np[offs[e]:offs[e + 1]]
            new_obs.append(ob)
        obs = new_obs
        if size < a.warm:
            continue
        for _ in range(a.updates_per_step * max(1, sum(sizes) // 32)):
            idx = rng.integers(0, size, a.batch)
            bo, bn = tb(buf, idx), tb(nbuf, idx)
            zp_t = torch.from_numpy(zprev_b[idx]).to(dev); z_t = torch.from_numpy(z_b[idx]).to(dev)
            a_t = torch.from_numpy(a_b[idx]).to(dev); r_t = torch.from_numpy(r_b[idx]).to(dev); d_t = torch.from_numpy(d_b[idx]).to(dev)
            with torch.no_grad():                                         # soft option-value target at s'
                s2, h2 = actor.state(bn)
                qn = torch.min(q1t(bn), q2t(bn))                          # [B, 2, NA]
                qo = []
                for zz in range(2):
                    lp = F.log_softmax(actor.action_logits(s2, h2, torch.full_like(z_t, zz), bn), -1)
                    qo.append((lp.exp() * (qn[:, zz] - a.alpha * lp)).sum(-1))
                qo = torch.stack(qo, -1)                                  # Q_Omega(s', z)
                plo = F.log_softmax(actor.option_logits(s2, bn["omask"]), -1)
                v2 = (plo.exp() * (qo - a.alpha * plo)).sum(-1)
                b2 = actor.beta(s2, z_t)
                cont_ok = bn["omask"].gather(1, z_t[:, None])[:, 0]
                u = torch.where(cont_ok, (1 - b2) * qo.gather(1, z_t[:, None])[:, 0] + b2 * v2, v2)
                y = r_t + a.gamma * (1 - d_t) * u
            q1a = q1(bo)[torch.arange(len(idx)), z_t, a_t]; q2a = q2(bo)[torch.arange(len(idx)), z_t, a_t]
            lq = F.mse_loss(q1a, y) + F.mse_loss(q2a, y)
            oq.zero_grad(set_to_none=True); lq.backward(); nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0); oq.step()
            s1, h1 = actor.state(bo)
            with torch.no_grad():
                qb = torch.min(q1(bo), q2(bo))
            lp = F.log_softmax(actor.action_logits(s1, h1, z_t, bo), -1)
            l_pi = (lp.exp() * (a.alpha * lp - qb.gather(1, z_t[:, None, None].expand(-1, 1, NA))[:, 0])).sum(-1).mean()
            qo_s = []
            for zz in range(2):
                lpz = F.log_softmax(actor.action_logits(s1, h1, torch.full_like(z_t, zz), bo), -1).detach()
                qo_s.append((lpz.exp() * (qb[:, zz] - a.alpha * lpz)).sum(-1))
            qo_s = torch.stack(qo_s, -1)
            plo1 = F.log_softmax(actor.option_logits(s1, bo["omask"]), -1)
            l_opt = (plo1.exp() * (a.alpha * plo1 - qo_s)).sum(-1).mean()
            v1 = (plo1.exp() * qo_s).sum(-1).detach()
            valid = zp_t < 2
            if valid.any():
                bt = actor.beta(s1[valid], zp_t[valid])
                adv = (qo_s[valid].gather(1, zp_t[valid][:, None])[:, 0] - v1[valid] + a.xi).detach()
                l_term = (bt * adv).mean()
            else:
                l_term = torch.zeros((), device=dev)
            la = l_pi + l_opt + l_term
            oa.zero_grad(set_to_none=True); la.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 5.0); oa.step()
            with torch.no_grad():
                for p, pt in zip(list(q1.parameters()) + list(q2.parameters()), list(q1t.parameters()) + list(q2t.parameters())):
                    pt.mul_(1 - a.tau).add_(a.tau * p)
            n_upd += 1
            if n_upd % 500 == 0:
                rec = dict(updates=n_upd, ticks=int(ticks), lq=round(lq.item(), 4), l_pi=round(l_pi.item(), 4),
                           l_opt=round(l_opt.item(), 4), l_term=round(float(l_term), 4), episodes=eps_done,
                           succ_recent=round(float(np.mean(succ[-200:])), 3) if succ else None,
                           coop_frac=round(float((z_t == 1).float().mean()), 3),
                           ticks_per_s=round(ticks / (time.time() - t0), 1))
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            if n_upd % 5000 == 0:
                torch.save(dict(actor=actor.state_dict(), ticks=ticks, updates=n_upd), out / "last.pt")
    torch.save(dict(actor=actor.state_dict(), ticks=ticks, updates=n_upd), out / "last.pt")
    venv.close()


if __name__ == "__main__":
    main()
