"""Parallel training environments for the RL baselines (graph MAPPO, ORION-adapted).

Each worker process (1 CPU) runs E sWArM-Sim episodes with the SAME simulator, tasks, success test and time limits
as the benchmark (swarm_sim.episode.Episode), on training seeds 6_000_000 + k (disjoint from the val/test seeds and
from the training-data seeds), N in 5..10, tasks and maps sampled as in the expert data. A decision holds the
command for R ticks. The simulator-step budget is counted in team ticks (sWArM's records: 14.1 M).

Reward (per robot; privileged quantities are allowed in the reward and in the centralized critic only):
  2.0 x clip(geodesic progress to the robot's expert target, +-0.5 m)   (Euclidean for followers' moving targets)
  -0.3 per contact onset of the robot, -0.005 per decision,
  +0.02 per decision while within 0.35 m of a formation / gather / swap target,
  +1 when the robot's static waypoint changes (patrol visit, follow leader waypoint), +2 on a sequence switch,
  +5 to every robot on task success.
"""
import multiprocessing as mp
import traceback

import numpy as np

from swarm_sim.core import DT
from swarm_sim.episode import Episode, make_spec

SEED0 = 6_000_000


class Env:
    def __init__(self, wid, k, R, builder):
        self.R, self.builder = R, builder
        self.rng = np.random.default_rng((wid, k))
        self.count = 0
        self.wid, self.k = wid, k
        self.reset()

    def reset(self):
        seed = SEED0 + int(self.rng.integers(0, 3_000_000))
        self.ep = ep = Episode(make_spec(seed), policy=None, record=False)
        self.T = int(ep.spec["time_limit"] / DT)
        self.tick = 0
        self.fields = {}
        self.prev_nav = [None] * ep.n
        self.prev_D = np.zeros(ep.n)
        self.frames = [ep.sim.camera()] * 3 if self.builder.needs_camera else None
        self.state = self.builder.reset(self)
        self._potential(first=True)
        return self.builder.obs(self)

    def _field(self, key, pt):
        if key not in self.fields:
            if len(self.fields) > 64:
                self.fields.clear()
            self.fields[key] = self.ep.m.distance_field(np.asarray(pt, float))
        return self.fields[key]

    def _potential(self, first=False):
        """Per robot: (distance to the expert target, key of its static nav point)."""
        ep = self.ep
        pose = ep.sim.pose
        tg = ep.stage.targets(pose)
        navs = ep.stage.nav_points(pose)
        D = np.zeros(ep.n); keys = []
        for i in range(ep.n):
            if navs[i] is not None:
                key = (round(float(navs[i][0]), 2), round(float(navs[i][1]), 2))
                F = self._field(key, navs[i])
                rc = ep.m.cell(pose[i:i + 1, :2])[0]
                d = F[rc[0], rc[1]] if 0 <= rc[0] < F.shape[0] and 0 <= rc[1] < F.shape[1] else np.inf
                if not np.isfinite(d):
                    d = float(np.linalg.norm(tg[i] - pose[i, :2]))
                if ep.stage.is_deposit_target():
                    d = max(d - 1.1, 0.0)
                D[i] = d
            else:
                key = None
                D[i] = float(np.linalg.norm(tg[i] - pose[i, :2]))
            keys.append(key)
        if first:
            self.prev_D, self.prev_nav = D, keys
        return D, keys, tg

    def step(self, act):
        ep, sim = self.ep, self.ep.sim
        n = ep.n
        cmd = self.builder.command(self, act)
        onset = np.zeros(n)
        k0 = ep.k
        tick0 = self.tick
        done = False; succ = False
        for r in range(self.R):
            if callable(cmd):
                c = cmd(r)
            else:
                c = cmd
            self.tick += 1
            ep.tick = self.tick
            pose = sim.pose.copy()
            ep.stage.update(pose)
            prev = sim.contact.copy()
            sim.step(c)
            onset += sim.contact & ~prev
            ep.t_stage += DT
            if self.frames is not None and r == self.R - 3:
                self.frames.append(sim.camera()); self.frames = self.frames[-3:]
            pose = sim.pose
            if ep.k == 0 and len(ep.steps) == 2:
                if (ep.switch == "done" and ep.stage.done(pose)) or (ep.switch == "30" and ep.t_stage >= 30.0):
                    if not ep._next_stage():
                        done = True
                        break
                    self.builder.on_stage(self)
            elif ep.stage.done(pose):
                done = succ = True
                break
            if self.tick >= self.T:
                done = True
                break
        if self.frames is not None:
            self.frames.append(sim.camera()); self.frames = self.frames[-3:]
        D, keys, tg = self._potential()
        rew = np.full(n, -0.005) - 0.3 * onset
        for i in range(n):
            if keys[i] != self.prev_nav[i] or ep.k != k0:
                rew[i] += 1.0 if (keys[i] != self.prev_nav[i] and ep.k == k0) else 0.0
            else:
                rew[i] += 2.0 * np.clip(self.prev_D[i] - D[i], -0.5, 0.5)
        if ep.k != k0:
            rew += 2.0
        if ep.stage.t in ("formation", "gather", "swap"):
            rew += 0.02 * (np.linalg.norm(tg - sim.pose[:, :2], axis=1) < 0.35)
        if succ:
            rew += 5.0
        self.prev_D, self.prev_nav = D, keys
        timeout = done and not succ
        info = dict(success=succ, ticks=self.tick, dt=self.tick - tick0, n=n, task=ep.spec["task"], timeout=timeout)
        return rew.astype(np.float32), done, info


def _worker(wid, E, R, builder_name, conn):
    try:
        import importlib
        mod, cls = builder_name.rsplit(".", 1)
        builder = getattr(importlib.import_module(mod), cls)()
        envs = [Env(wid, k, R, builder) for k in range(E)]
        conn.send([builder.obs(e) for e in envs])
        while True:
            msg = conn.recv()
            if msg is None:
                break
            out = []
            for e, a in zip(envs, msg):
                rew, done, info = e.step(a)
                if done:
                    info["final_value_obs"] = builder.obs(e) if info["timeout"] else None
                    ob = e.reset()
                else:
                    ob = builder.obs(e)
                out.append((ob, rew, done, info))
            conn.send(out)
    except Exception:
        conn.send(("ERROR", traceback.format_exc()))


class VecEnv:
    """W worker processes x E envs each. step(actions: list per env) -> list of (obs, rew, done, info)."""

    def __init__(self, W, E, R, builder_name):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(W):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(w, E, R, builder_name, b), daemon=True)
            p.start()
            self.conns.append(a); self.procs.append(p)
        self.W, self.E = W, E
        first = [c.recv() for c in self.conns]
        for f in first:
            if isinstance(f, tuple) and f[0] == "ERROR":
                raise RuntimeError(f[1])
        self.obs = [o for f in first for o in f]

    def step(self, actions):
        for w, c in enumerate(self.conns):
            c.send(actions[w * self.E:(w + 1) * self.E])
        out = []
        for c in self.conns:
            r = c.recv()
            if isinstance(r, tuple) and r[0] == "ERROR":
                raise RuntimeError(r[1])
            out += r
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except Exception:
                pass
