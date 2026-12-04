"""Episode generation, the 15 Hz loop (expert / policy / mux) and the state-only recorder.

An episode is fully defined by a JSON-able `spec` (seed, world, N, drives, deposits, starts, yaw, mission), so
any recorded episode can be replayed and its images re-rendered exactly. Recorded per tick and robot (npz):
    pose f32[3]  vel f16[3] (body, measured)  cmd_exec f16[3]  cmd_expert f16[3]  anchor f16[3]
    target f16[2] (expert target)  phase i1  policy bool  contact bool  instr i2 (index into meta.instructions)
About 45 B per robot-tick before compression.
"""
import json
import math
from pathlib import Path

import numpy as np

from .core import DT, World
from .expert import Expert
from .tasks import SLOT_MODE, Stage, antipodal_starts, instruction, sample_mission, time_limit, TASKS
from .worlds import SMALL_WORLDS, WORLDS, Map, place_deposits

_MAPS = {}


def get_map(name):
    if name not in _MAPS:
        _MAPS[name] = Map(name)
    return _MAPS[name]


def make_spec(seed, n=None, task=None, world=None, n_range=(5, 10)):
    """Sample a valid episode. Returns a JSON-able dict."""
    rng = np.random.default_rng(seed)
    for _ in range(100):
        nn = int(n or rng.integers(n_range[0], n_range[1] + 1))
        cands = [w for w in WORLDS if SMALL_WORLDS.get(w, 99) >= nn]
        wname = world or str(rng.choice(cands))
        base = get_map(wname)
        try:
            deps = place_deposits(base, rng)
        except RuntimeError:
            if world:
                raise
            continue
        m = base.with_deposits(deps)
        tk = task or str(rng.choice(TASKS))
        if tk == "swap" and rng.random() < 0.3:
            starts = antipodal_starts(m, rng, nn)
        elif tk == "follow":                                    # the team starts gathered, ready to form a column
            c = m.sample(1, rng, clearance=1.0, avoid=[d[:2] for d in deps], avoid_sep=3.0)
            starts = None if c is None else m.sample(nn, rng, min_sep=1.1, clearance=0.5, near=c[0],
                                                     near_r=1.5 + 0.35 * nn, avoid=[d[:2] for d in deps])
        else:
            starts = m.sample(nn, rng, min_sep=1.2, clearance=0.5,
                              avoid=[d[:2] for d in deps], avoid_sep=1.2)
        if starts is None:
            continue
        mis = sample_mission(rng, nn, deps, m, starts, task=tk)
        if mis is None:
            continue
        drives = [str(x) for x in rng.choice(["diff", "omni"], nn)]
        tl = estimate_time(m, deps, np.asarray(starts), mis, nn)
        if tl is None:
            continue
        return dict(seed=int(seed), world=wname, n=nn, task=tk, drives=drives,
                    deposits=[[float(x), float(y), float(h), list(map(int, c))] for x, y, h, c in deps],
                    starts=np.asarray(starts).tolist(), yaw=rng.uniform(-math.pi, math.pi, nn).tolist(),
                    mission=mis, time_limit=tl)
    raise RuntimeError(f"no valid episode for seed {seed}")


def _geo(m, a, b):
    D = m.distance_field(np.asarray(b))
    r, c = m.cell(np.asarray(a))[0]
    H, W = m.shape
    if not (0 <= r < H and 0 <= c < W):
        return None
    v = np.inf
    for k in (1, 2, 4):                                  # deposits are obstacles: widen until a free cell
        v = D[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1].min()
        if np.isfinite(v):
            break
    return float(v) if np.isfinite(v) else None


def geo_cost(m, starts, goals):
    """Geodesic path length from every start to every goal [n, n] (unreachable -> 1e6)."""
    C = np.full((len(starts), len(goals)), 1e6)
    for j, g in enumerate(goals):
        D = m.distance_field(np.asarray(g))
        for i, s in enumerate(starts):
            r, c = m.cell(np.asarray(s))[0]
            H, W = m.shape
            if 0 <= r < H and 0 <= c < W:
                for k in (1, 2, 4):
                    v = D[max(r - k, 0):r + k + 1, max(c - k, 0):c + k + 1].min()
                    if np.isfinite(v):
                        C[i, j] = v
                        break
    return C


def estimate_time(m, deps, starts, mis, n, slack=1.6, base=25.0):
    """Time limit from the geodesic length each robot must travel (None if a target is unreachable)."""
    t = mis["type"]
    dp = [np.array(d[:2]) for d in deps]
    if t == "sequence":
        a = estimate_time(m, deps, starts, mis["steps"][0], n, slack, base)
        return None if a is None else a + time_limit(mis["steps"][1]["type"], n) + 30.0
    if t in ("formation", "gather", "swap"):
        goals = np.asarray(mis["slots"] if t != "swap" else mis["goals"])
        C = geo_cost(m, starts, goals)
        if t == "swap":
            L = np.diag(C)
        else:
            from scipy.optimize import linear_sum_assignment
            r, c = linear_sum_assignment(C)                     # the expert's (geodesic) assignment
            L = C[r, c]
        if (L >= 1e6).any():
            return None
        return base + slack * float(L.max()) / 0.5 + 2.0 * n
    if t == "patrol":
        W = len(mis["waypoints"])
        worst = 0.0
        for i in range(n):
            route = [mis["waypoints"][(i + k) % W] for k in range(W)]
            pts = [starts[i]] + [dp[k] for k in route]
            L = 0.0
            for a, b in zip(pts[:-1], pts[1:]):
                g = _geo(m, a, b)
                if g is None:
                    return None
                L += g
            worst = max(worst, L)
        return base + 2.0 * worst / 0.5 + 4.0 * n
    if t == "follow":
        a, b = mis["waypoints"]
        g1, g2 = _geo(m, starts[mis["leader"]], dp[a]), _geo(m, dp[a], dp[b])
        if g1 is None or g2 is None:
            return None
        return base + 30.0 + 2.0 * (g1 + g2) / 0.35 + 3.0 * n
    return time_limit(t, n)


class Episode:
    """Runs one spec. `policy` (optional) must provide reset(ep) and command(ep, tick) -> body twists [N, 3];
    `mux(ep, tick) -> bool[N]` says who drives (True = policy). The expert always runs and labels."""

    def __init__(self, spec, policy=None, mux=None, record=True):
        self.spec = spec
        self.rng = np.random.default_rng(spec["seed"] + 7)
        n = spec["n"]
        self.n = n
        deps = [(x, y, h, tuple(c)) for x, y, h, c in spec["deposits"]]
        self.deposits = deps
        self.m = get_map(spec["world"]).with_deposits(deps)
        self.sim = World(get_map(spec["world"]).world, n, spec["drives"], deps, seed=spec["seed"])
        self.sim.pose[:, :2] = np.asarray(spec["starts"])
        self.sim.pose[:, 2] = np.asarray(spec["yaw"])
        self.expert = Expert(self.m, spec["drives"], self.rng)
        mis = spec["mission"]
        self.steps = mis["steps"] if mis["type"] == "sequence" else [mis]
        self.switch = mis.get("switch")
        self.k = 0
        self.stage = self._make_stage(self.steps[0], self.sim.pose.copy())
        self.expert.set_stage(self.stage)
        self.instructions = []
        self._set_instr()
        self.policy, self.mux, self.record = policy, mux, record
        self.t_stage = 0.0
        self.log = {k: [] for k in ("pose", "vel", "cmd_exec", "cmd_expert", "anchor", "target", "phase",
                                    "policy", "contact", "instr", "stage")}
        self.success, self.t_success = False, None
        self.tick = 0
        if policy is not None:
            policy.reset(self)

    def _make_stage(self, mis, pose):
        cost = geo_cost(self.m, pose[:, :2], np.asarray(mis["slots"])) if mis["type"] in ("formation", "gather") else None
        return Stage(mis, self.deposits, pose, self.rng, cost=cost)

    def _set_instr(self):
        self.instr_idx = np.zeros(self.n, np.int16)
        for i in range(self.n):
            txt = instruction(self.stage.mis, i, self.deposits)
            if txt not in self.instructions:
                self.instructions.append(txt)
            self.instr_idx[i] = self.instructions.index(txt)

    def _next_stage(self):
        b = self.steps[1]
        pose = self.sim.pose
        for _ in range(50):
            mis = sample_mission(self.rng, self.n, self.deposits, self.m, pose[:, :2].copy(), task=b["type"],
                                 allow_seq=False)
            if mis is not None:
                break
        else:
            return False
        self.steps[1] = mis
        self.k = 1
        self.stage = self._make_stage(mis, pose.copy())
        self.expert.set_stage(self.stage)
        self.t_stage = 0.0
        self._set_instr()
        return True

    def observe(self):
        """Per-robot non-visual observation at the current tick (used by policies and the recorder)."""
        return dict(pose=self.sim.pose.copy(), vel=self.sim.vel.copy(), anchor=self.stage.anchor(self.sim.pose),
                    instr=[self.instructions[k] for k in self.instr_idx])

    def run(self):
        T = int(self.spec["time_limit"] / DT)
        for tick in range(T):
            self.tick = tick + 1
            pose = self.sim.pose.copy()
            self.stage.update(pose)
            cmd_e, tg = self.expert.command(pose, self.sim.vel.copy(), DT)
            drive = np.zeros(self.n, bool)
            cmd = cmd_e
            if self.policy is not None:
                cmd_p = self.policy.command(self, tick)        # always: keeps camera history and messages flowing
                drive = self.mux(self, tick) if self.mux is not None else np.ones(self.n, bool)
                cmd = np.where(drive[:, None], cmd_p, cmd_e).astype(np.float32)
                if hasattr(self.policy, "prev_cmd"):
                    self.policy.prev_cmd = cmd                   # the policy sees what was actually executed
            if self.record:
                speed = np.hypot(self.sim.vel[:, 0], self.sim.vel[:, 1])
                L = self.log
                L["pose"].append(pose); L["vel"].append(self.sim.vel.copy())
                L["cmd_exec"].append(cmd); L["cmd_expert"].append(cmd_e)
                L["anchor"].append(self.stage.anchor(pose)); L["target"].append(tg)
                L["phase"].append(self.stage.phase(pose, speed, tg)); L["policy"].append(drive)
                L["instr"].append(self.instr_idx.copy()); L["stage"].append(self.k)
            self.sim.step(cmd)
            if self.record:
                self.log["contact"].append(self.sim.contact.copy())
            self.t_stage += DT
            pose = self.sim.pose
            if self.k == 0 and len(self.steps) == 2:
                if (self.switch == "done" and self.stage.done(pose)) or (self.switch == "30" and self.t_stage >= 30.0):
                    if not self._next_stage():
                        break
                continue
            if self.stage.done(pose):
                self.success, self.t_success = True, (tick + 1) * DT
                break
        return self.result()

    def result(self):
        return dict(seed=self.spec["seed"], world=self.spec["world"], n=self.n, task=self.spec["task"],
                    success=self.success, t_success=self.t_success, progress=self.stage.progress(self.sim.pose),
                    collisions=int(self.sim.onsets), stall_events=int(self.expert.stall_events),
                    ticks=int(self.tick), sim_s=round(self.tick / 15, 1), stage=self.k,
                    time_limit=self.spec["time_limit"])

    def save(self, path):
        L = self.log
        arr = dict(pose=np.asarray(L["pose"], np.float32), vel=np.asarray(L["vel"], np.float16),
                   cmd_exec=np.asarray(L["cmd_exec"], np.float16), cmd_expert=np.asarray(L["cmd_expert"], np.float16),
                   anchor=np.asarray(L["anchor"], np.float16), target=np.asarray(L["target"], np.float16),
                   phase=np.asarray(L["phase"], np.int8), policy=np.asarray(L["policy"], bool),
                   contact=np.asarray(L["contact"], bool), instr=np.asarray(L["instr"], np.int16),
                   stage=np.asarray(L["stage"], np.int8))
        spec = dict(self.spec)
        spec["mission"] = dict(spec["mission"])
        if spec["mission"]["type"] == "sequence":
            spec["mission"]["steps"] = self.steps                    # the instantiated second step
        meta = dict(spec=spec, instructions=self.instructions, result=self.result(), slots=SLOT_MODE)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arr)


def load(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return meta, {k: z[k] for k in z.files if k != "meta"}
