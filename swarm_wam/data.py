"""Training samples from the state-only episodes (swarm_sim/episode.py npz files). Images and range rings are NOT
built here: each sample carries the scene (world, deposits, every robot's pose at t and t-2) and the GPU renderer
(swarm_sim/render_torch.py) produces them in the training loop.

One sample = (episode, tick t, robot i):
  inputs   twist, anchor, previous executed command, instruction words, K <= 6 neighbour messages
  message  neighbour j, sent `age` ticks ago (1..8, i.e. up to one replanning period): the kinematic rollout of j's
           EXECUTED commands from its pose at t-age over 0.53/1/2 s (in j's frame), + noise; j's phase one-hot;
           the age; j's pose at t-age relative to the receiver at t. Dropped with probability p_drop.
  targets  actions = expert chunk, actions_exec = executed chunk (dynamics condition), exec_ok,
           f_res = own + neighbours' positions at t + 8/15/30 in the ego frame minus constant velocity,
           risk = (stall, collision) over the chunk, phase, event.
"""
import glob
import json
import math

import numpy as np

from swarm_sim.baselines import rollout_chunk, rollout_twist
from swarm_sim.tasks import SLOT_MODE, encode, vocabulary
from swarm_wam.model import N_HOR, N_PHASE

HOR = (8, 15, 30)
CHUNK = 30
SCALE = np.array([0.5, 0.5, 1.5], np.float32)        # command normalisation (vmax, vmax, wmax)
K, R_COMM = 6, 5.0
STALL_DISP, STALL_GOAL = 0.2, 1.0
MAX_R = 10


def to_ego(xy, pose):
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    d = xy - pose[..., :2]
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Episodes:
    """All episodes of one or more directories, in memory (states only: a few GB for the full corpus)."""

    def __init__(self, dirs, only_success=True, n_range=(5, 10), max_eps=None, route=False):
        files = sorted(f for d in dirs for f in glob.glob(f"{d}/**/*.npz", recursive=True))
        self.eps = []
        for f in files[:max_eps] if max_eps else files:
            z = np.load(f)
            meta = json.loads(str(z["meta"]))
            if meta.get("slots", "shared") != SLOT_MODE:              # anchors/labels depend on the slot mode
                raise ValueError(f"{f}: recorded with SWARM_SLOTS={meta.get('slots', 'shared')}, now {SLOT_MODE}")
            if only_success and not meta["result"]["success"]:
                continue
            if not (n_range[0] <= meta["spec"]["n"] <= n_range[1]):
                continue
            arr = {k: z[k] for k in z.files if k != "meta"}
            arr["pose"] = arr["pose"].astype(np.float32)
            for k in ("vel", "cmd_exec", "cmd_expert", "anchor", "target"):
                arr[k] = arr[k].astype(np.float32)
            if route:                                                 # precomputed by swarm_wam.route
                arr["route"] = np.load(f + ".route.npy")
            self.eps.append((meta, arr))
        vocab = vocabulary()
        self.vocab_idx = {w: i for i, w in enumerate(vocab)}
        self.words = [np.array([encode(t, self.vocab_idx) for t in m["instructions"]], np.int64) for m, _ in self.eps]

    def index(self, stride=4, hist=2):
        """(episode, t, robot) triples with a full chunk ahead and `hist` ticks behind."""
        out = []
        for e, (meta, a) in enumerate(self.eps):
            T, n = a["pose"].shape[:2]
            for t in range(hist, T - CHUNK - 1, stride):
                for i in range(n):
                    out.append((e, t, i))
        return np.array(out, np.int64)


def plan_prior(pl, Pm, age, P, H=HOR):
    """Where a neighbour will be at t + H (receiver's ego frame at t), from its message alone: its broadcast plan
    pl [3, 2] (sender's frame at the send time, positions after HOR ticks), its pose Pm at the send time and the
    message age in ticks. Piecewise-linear in time through (0, Pm), (8, .), (15, .), (30, .), extrapolated after
    30 ticks with the last segment's velocity. A fixed geometric layer, no learning."""
    c, s = np.cos(Pm[2]), np.sin(Pm[2])
    w = Pm[:2] + np.stack([c * pl[:, 0] - s * pl[:, 1], s * pl[:, 0] + c * pl[:, 1]], -1)       # world [3, 2]
    kt = np.array([0.0, *HOR]); kx = np.concatenate([Pm[None, :2], w])
    q = age + np.array(H, np.float64)
    out = np.stack([np.interp(q, kt, kx[:, d]) for d in (0, 1)], -1)
    late = q > kt[-1]
    if late.any():
        v = (kx[-1] - kx[-2]) / (kt[-1] - kt[-2])
        out[late] = kx[-1] + (q[late, None] - kt[-1]) * v
    return to_ego(out, P)


def sample(eps, e, t, i, rng, train=True, p_drop=0.15, plan_noise=0.05, use_plan=True):
    meta, a = eps.eps[e]
    spec = meta["spec"]
    pose, vel = a["pose"], a["vel"]
    n = pose.shape[1]
    P = pose[t, i]
    out = dict(world=spec["world"], ego=i, n=n,
               robots_t=pose[t], robots_prev=pose[t - 2],
               deposits=np.array([[d[0], d[1], d[2], k] for k, d in enumerate(spec["deposits"])], np.float32))
    out["twist"] = vel[t, i] / SCALE
    an = a["anchor"][t, i].copy()
    out["anchor"] = np.array([an[0] / 5.0, an[1] / 5.0, an[2]], np.float32)
    out["prev_action"] = a["cmd_exec"][t - 1, i] / SCALE
    out["route"] = a["route"][t, i].astype(np.float32) if "route" in a else np.zeros(3, np.float32)
    out["words"] = eps.words[e][a["instr"][t, i]]
    # ---- neighbours (true positions decide who is in radio range, as the radio would)
    d = np.linalg.norm(pose[t, :, :2] - P[:2], axis=1)
    d[i] = np.inf
    nb = [j for j in np.argsort(d) if d[j] < R_COMM][:K]
    plan = np.zeros((K, 2 * N_HOR), np.float32)
    phase = np.zeros((K, N_PHASE), np.float32)
    age = np.zeros(K, np.float32)
    rel = np.zeros((K, 3), np.float32)
    present = np.zeros(K, bool)
    fut = np.zeros((1 + K, N_HOR, 2), np.float32)
    H = np.array(HOR)
    # own future residual over constant velocity (ego frame at t)
    own_cv = rollout_twist(P, vel[t, i], HOR)                               # world xy [3, 2]
    fut[0] = to_ego(pose[t + H, i, :2], P) - to_ego(own_cv, P)
    for k, j in enumerate(nb):
        ag = int(rng.integers(1, 9)) if train else 4
        tm = max(t - ag, 0)
        Pm = pose[tm, j]
        roll = rollout_chunk(Pm, a["cmd_exec"][tm:tm + CHUNK, j], HOR) if tm + CHUNK <= len(pose) else \
            rollout_twist(Pm, vel[tm, j], HOR)
        pl = to_ego(roll, Pm)                                               # in the sender's frame
        if train:
            pl = pl + rng.normal(0, plan_noise, pl.shape)
        plan[k] = pl.reshape(-1) if use_plan else 0.0
        ph = int(a["phase"][tm, j])
        phase[k, max(ph, 0)] = 1.0
        age[k] = (t - tm) / 15.0
        r = to_ego(Pm[:2], P)
        rel[k] = (r[0], r[1], wrap(Pm[2] - P[2]))
        present[k] = not (train and rng.random() < p_drop)
        cv = rollout_twist(pose[t, j], vel[t, j], HOR)
        fut[1 + k] = to_ego(pose[t + H, j, :2], P) - to_ego(cv, P)
    out.update(nb_plan=plan, nb_phase=phase, nb_age=age, nb_rel=rel, nb_present=present, f_res=fut)
    # ---- action targets
    out["actions"] = a["cmd_expert"][t:t + CHUNK, i] / SCALE
    out["actions_exec"] = a["cmd_exec"][t:t + CHUNK, i] / SCALE
    out["exec_ok"] = not a["policy"][t:t + CHUNK, i].any()
    # ---- risk, phase, event
    disp = np.linalg.norm(pose[t + CHUNK, i, :2] - P[:2])
    far = np.linalg.norm(a["target"][t, i] - P[:2]) > STALL_GOAL
    ph_now = int(a["phase"][t, i])
    stall = disp < STALL_DISP and far and ph_now != 3
    coll = bool(a["contact"][t:t + CHUNK, i].any())
    out["risk"] = np.array([stall, coll], np.float32)
    out["phase"] = max(ph_now, 0)
    sp = np.hypot(vel[t:t + CHUNK, i, 0], vel[t:t + CHUNK, i, 1])
    dmin = min((np.linalg.norm(pose[t:t + CHUNK, j, :2] - pose[t:t + CHUNK, i, :2], axis=1).min() for j in range(n) if j != i),
               default=np.inf)
    out["event"] = bool(stall or coll or (a["phase"][t:t + CHUNK, i] == 2).any() or np.ptp(sp) > 0.15 or dmin < 1.0)
    return out


def collate(items, bank):
    """Stack a list of samples; images and rings are rendered by the caller with `bank` (see train.py)."""
    import torch
    B = len(items)
    keys_f = ("twist", "anchor", "prev_action", "route", "nb_plan", "nb_phase", "nb_age", "nb_rel", "f_res",
              "actions", "actions_exec", "risk")
    b = {k: torch.from_numpy(np.stack([it[k] for it in items]).astype(np.float32)) for k in keys_f}
    b["words"] = torch.from_numpy(np.stack([it["words"] for it in items]))
    b["nb_present"] = torch.from_numpy(np.stack([it["nb_present"] for it in items]))
    b["exec_ok"] = torch.tensor([it["exec_ok"] for it in items])
    b["event"] = torch.tensor([it["event"] for it in items])
    b["phase"] = torch.tensor([it["phase"] for it in items])
    rob_t = np.zeros((B, MAX_R, 3), np.float32)
    rob_p = np.zeros((B, MAX_R, 3), np.float32)
    ok = np.zeros((B, MAX_R), bool)
    for k, it in enumerate(items):
        n = it["n"]
        rob_t[k, :n], rob_p[k, :n], ok[k, :n] = it["robots_t"], it["robots_prev"], True
    b["_scene"] = dict(world_ids=[bank.idx[it["world"]] for it in items], deposits=np.stack([it["deposits"] for it in items]),
                       rob_t=rob_t, rob_prev=rob_p, rob_ok=ok, ego=np.array([it["ego"] for it in items]))
    return b


def render_inputs(b, bank, device, use_camera=True, use_ring=True):
    """Adds image [B, 6, 48, 64] (current + t-2 frames) and ring [B, 16] (normalised) to the batch, on device."""
    import torch
    from swarm_sim.render_torch import camera, ring
    sc = b.pop("_scene")
    b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
    s_t = bank.scene(sc["world_ids"], sc["deposits"], sc["rob_t"], sc["rob_ok"], sc["ego"])
    s_p = bank.scene(sc["world_ids"], sc["deposits"], sc["rob_prev"], sc["rob_ok"], sc["ego"])
    ego_t = s_t["robots"][torch.arange(len(sc["ego"]), device=device), s_t["ego"]]
    ego_p = s_p["robots"][torch.arange(len(sc["ego"]), device=device), s_p["ego"]]
    with torch.no_grad():
        img = torch.cat([camera(s_t, ego_t), camera(s_p, ego_p)], 1)
        rg = ring(s_t, ego_t) / 6.0
    b["image"] = img if use_camera else torch.zeros_like(img)
    b["ring"] = rg if use_ring else torch.zeros_like(rg)
    return b
