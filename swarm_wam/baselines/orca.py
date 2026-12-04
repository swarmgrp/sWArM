"""Geodesic + ORCA baselines (no learning), decentralized.

  GeoORCA(prioritized=False)  preferred velocity = steepest descent of the static-map geodesic field to the robot's
                              own goal (the same field the route hint comes from), collision avoidance = ORCA
                              (van den Berg et al. 2011; RVO2's 2-D linear programs, ported below) against the
                              radio neighbours (delayed positions and velocities) and the nearby static walls.
  GeoORCA(prioritized=True)   + decentralized priorities: each robot carries a priority (unique id order,
                              broadcast); ORCA responsibility 1.0 / 0.5 / 0.3 towards higher / equal / lower
                              neighbours; "make way" (a slow robot in front of a moving higher-priority neighbour
                              steps aside); local deadlock recovery (a robot that moves < 0.2 m in 2 s while > 1 m
                              from its goal: if it is the lowest-priority robot within 1.5 m it sidesteps 1.5 s,
                              if it is the highest it drops its priority below that group's).
Follow (both): the leader (named in the instruction) drives to its waypoint at 0.35 m/s and waits while no
teammate is heard within 2.5 m; followers build a column from broadcast ranks (leader 0; a follower takes as
predecessor the heard robot with the lowest rank and broadcasts rank + 1) and aim 1 m behind the predecessor
along its heard trail.
Holonomic velocities are converted to body twists exactly as for the expert (diff: turn-then-go).
"""
import math

import numpy as np

from swarm_sim.core import DT, RADIUS
from swarm_sim.expert import Expert, VMAX, VMAX_LEADER
from swarm_sim.tasks import FOLLOW_GAP
from swarm_wam.baselines.common import Radio, approach, deposit_goal, leader_of, own_goals, world_vel

EPS = 1e-6


# ---------------------------------------------------------------------------- ORCA linear programs (RVO2 port)
def _det(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _lp1(lines, no, radius, opt, dir_opt):
    pt, dr = lines[no]
    dot = pt @ dr
    disc = dot * dot + radius * radius - pt @ pt
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    tl, tr = -dot - sq, -dot + sq
    for i in range(no):
        pi, di = lines[i]
        den = _det(dr, di)
        num = _det(di, pt - pi)
        if abs(den) <= EPS:
            if num < 0.0:
                return None
            continue
        t = num / den
        if den >= 0.0:
            tr = min(tr, t)
        else:
            tl = max(tl, t)
        if tl > tr:
            return None
    if dir_opt:
        return pt + (tr if opt @ dr > 0.0 else tl) * dr
    t = dr @ (opt - pt)
    return pt + min(max(t, tl), tr) * dr


def _lp2(lines, radius, opt, dir_opt):
    if dir_opt:
        res = opt * radius
    elif opt @ opt > radius * radius:
        res = opt / np.linalg.norm(opt) * radius
    else:
        res = opt.copy()
    for i, (pi, di) in enumerate(lines):
        if _det(di, pi - res) > 0.0:
            r = _lp1(lines, i, radius, opt, dir_opt)
            if r is None:
                return i, res
            res = r
    return len(lines), res


def _lp3(lines, n_obst, begin, radius, res):
    dist = 0.0
    for i in range(begin, len(lines)):
        pi, di = lines[i]
        if _det(di, pi - res) > dist:
            proj = list(lines[:n_obst])
            for j in range(n_obst, i):
                pj, dj = lines[j]
                d = _det(di, dj)
                if abs(d) <= EPS:
                    if di @ dj > 0.0:
                        continue
                    p = 0.5 * (pi + pj)
                else:
                    p = pi + (_det(dj, pi - pj) / d) * di
                dd = dj - di
                proj.append((p, dd / max(np.linalg.norm(dd), EPS)))
            k, r = _lp2(proj, radius, np.array([-di[1], di[0]]), True)
            if k >= len(proj):
                res = r
            dist = _det(di, pi - res)
    return res


def _orca_line(rel_p, rel_v, my_v, r, tau, resp, dt):
    """ORCA half-plane (point, direction) for one neighbour/obstacle; resp = share of the avoidance taken."""
    dist2 = rel_p @ rel_p
    r2 = r * r
    if dist2 > r2:
        w = rel_v - rel_p / tau
        wl2 = w @ w
        dot1 = w @ rel_p
        if dot1 < 0.0 and dot1 * dot1 > r2 * wl2:
            wl = math.sqrt(wl2)
            uw = w / max(wl, EPS)
            direction = np.array([uw[1], -uw[0]])
            u = (r / tau - wl) * uw
        else:
            leg = math.sqrt(dist2 - r2)
            if _det(rel_p, w) > 0.0:
                direction = np.array([rel_p[0] * leg - rel_p[1] * r, rel_p[0] * r + rel_p[1] * leg]) / dist2
            else:
                direction = -np.array([rel_p[0] * leg + rel_p[1] * r, -rel_p[0] * r + rel_p[1] * leg]) / dist2
            u = (rel_v @ direction) * direction - rel_v
    else:
        w = rel_v - rel_p / dt
        wl = float(np.linalg.norm(w))
        uw = w / max(wl, EPS)
        direction = np.array([uw[1], -uw[0]])
        u = (r / dt - wl) * uw
    return (my_v + resp * u, direction)


def orca_velocity(p, v, pref, vmax, nbrs, obst, tau=3.0, tau_obst=1.0, dt=DT):
    """nbrs: [(pos, vel, resp)], obst: [closest wall point] -> new world velocity [2]."""
    lines = []
    for q in obst:                                                     # static: full responsibility, v = 0
        lines.append(_orca_line(q - p, v, v, RADIUS + 0.04, tau_obst, 1.0, dt))
    n_obst = len(lines)
    for q, vq, resp in nbrs:
        lines.append(_orca_line(q - p, v - vq, v, 2 * RADIUS + 0.06, tau, resp, dt))
    k, res = _lp2(lines, vmax, pref, False)
    if k < len(lines):
        res = _lp3(lines, n_obst, k, vmax, res)
    return res


def wall_points(segs, p, rng=1.0):
    """Closest point of every static segment within `rng` of the robot's surface."""
    a, b = segs[:, :2], segs[:, 2:4]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
    q = a + t[:, None] * ab
    d = np.linalg.norm(q - p, axis=1)
    return q[d < RADIUS + rng]


# ---------------------------------------------------------------------------- policy
class GeoORCA:
    def __init__(self, prioritized=False, tau=3.0, seed=0):
        self.prioritized, self.tau, self.seed = prioritized, tau, seed

    def reset(self, ep):
        n = self.n = ep.n
        self.rng = np.random.default_rng(ep.spec["seed"] + 991)
        self.nav = Expert(ep.m, ep.spec["drives"], self.rng)              # used only for _pref / _to_body / fields
        self.radio = Radio(n)
        self.segs = np.asarray(ep.sim.segs, np.float64)
        self.prio = self.rng.permutation(n).astype(float)                # unique ids, broadcast
        self.hist = [[] for _ in range(n)]
        self.side = np.zeros(n); self.side_dir = np.zeros((n, 2)); self.cool = np.zeros(n)
        self.trail = [dict() for _ in range(n)]                           # receiver -> sender -> heard positions
        self.rank = np.full(n, np.inf)
        self.stage_id = None

    def _new_stage(self, ep):
        self.stage_id = id(ep.stage)
        self.hist = [[] for _ in range(self.n)]
        self.nav.fields = {}
        self.rank[:] = np.inf
        ld = leader_of(ep)
        if ld is not None:
            self.rank[ld] = 0.0

    def command(self, ep, tick):
        if id(ep.stage) != self.stage_id:
            self._new_stage(ep)
        pose = ep.sim.pose.copy()
        p = pose[:, :2]
        vw = world_vel(pose, ep.sim.vel)
        goals = own_goals(ep)
        ld = leader_of(ep)
        dep = deposit_goal(ep)
        follow = ld is not None
        n = self.n
        inbox = [self.radio.inbox(i) for i in range(n)]
        tg = np.full((n, 2), np.nan)
        vmax = np.full(n, VMAX)
        navs = [None] * n
        for i in range(n):                                                # --- own target
            if np.isfinite(goals[i]).all():
                tg[i] = approach(goals[i], p[i]) if dep else goals[i]
                navs[i] = goals[i]
                if follow and i == ld:
                    near = any(np.linalg.norm(q[:2] - p[i]) < 2.5 for _, q, _, _ in inbox[i])
                    vmax[i] = VMAX_LEADER if near else 0.0
            elif follow:                                                  # follower: column from broadcast ranks
                for j, q, _, b in inbox[i]:
                    tr = self.trail[i].setdefault(j, [q[:2].copy()])
                    if np.linalg.norm(tr[-1] - q[:2]) > 0.1:
                        tr.append(q[:2].copy()); del tr[:-400]
                ranked = [(b.get("rank", np.inf), np.linalg.norm(q[:2] - p[i]), j, q) for j, q, _, b in inbox[i]]
                ranked = [r for r in ranked if np.isfinite(r[0])]
                if ranked:
                    rk, _, j, q = min(ranked)
                    self.rank[i] = rk + 1
                    tg[i] = self._trail_point(self.trail[i][j], FOLLOW_GAP)
                elif inbox[i]:
                    j, q = inbox[i][0][0], inbox[i][0][1]
                    tg[i] = q[:2] if np.linalg.norm(q[:2] - p[i]) > 1.2 else p[i]
                else:
                    tg[i] = p[i]
        if follow and self.prioritized:
            self.prio = np.where(np.isfinite(self.rank), n - self.rank, 0.0)
        # --- preferred velocities
        vps = np.zeros((n, 2))
        for i in range(n):
            if vmax[i] > 0 and np.isfinite(tg[i]).all():
                vps[i] = self.nav._pref(i, p[i], tg[i], navs[i], vmax[i])
        if self.prioritized:
            self._deadlock(p, tg, inbox, follow, ld)
            for i in range(n):
                if self.side[i] > 0:
                    vps[i] = 0.6 * VMAX * self.side_dir[i]
            for j in range(n):                                            # make way (receiver-side decision)
                if np.linalg.norm(vps[j]) > 0.15:
                    continue
                for h, q, _, b in inbox[j]:
                    u = b.get("u")
                    if u is None or b.get("prio", -1) <= self.prio[j] or not b.get("moving", False):
                        continue
                    rel = p[j] - q[:2]
                    along, lat = rel @ u, u[0] * rel[1] - u[1] * rel[0]
                    if 0 < along < 1.5 and abs(lat) < 0.6:
                        vps[j] = vps[j] + 0.35 * np.array([-u[1], u[0]]) * (1.0 if lat >= 0 else -1.0)
        # --- ORCA
        out = np.zeros((n, 3), np.float32)
        for i in range(n):
            nb = []
            for j, q, vq, b in inbox[i]:
                if self.prioritized:
                    pj = b.get("prio", 0.0)
                    resp = 1.0 if pj > self.prio[i] else 0.5 if pj == self.prio[i] else 0.3
                else:
                    resp = 0.5
                nb.append((q[:2], vq, resp))
            vm = max(vmax[i], 0.6 * VMAX if self.side[i] > 0 else 0.0)
            v = orca_velocity(p[i], vw[i], vps[i], max(vm, 1e-3), nb, wall_points(self.segs, p[i]), tau=self.tau)
            if vm <= 0:
                v = np.zeros(2)
            out[i] = self.nav._to_body(i, pose[i], v)
        # --- broadcast for the next tick
        bc = []
        for i in range(n):
            d = tg[i] - p[i] if np.isfinite(tg[i]).all() else np.zeros(2)
            nd = float(np.linalg.norm(d))
            bc.append(dict(prio=float(self.prio[i]), rank=float(self.rank[i]),
                           u=d / nd if nd > 0.3 else None, moving=bool(np.linalg.norm(vps[i]) > 1e-3)))
        self.radio.post(pose, vw, bc)
        return out

    @staticmethod
    def _trail_point(tr, back):
        acc, prev = 0.0, tr[-1]
        for q in reversed(tr[:-1]):
            seg = float(np.linalg.norm(prev - q))
            if acc + seg >= back:
                return prev + (q - prev) * ((back - acc) / max(seg, 1e-9))
            acc += seg; prev = q
        return tr[0]

    def _deadlock(self, p, tg, inbox, follow, ld):
        for i in range(self.n):
            self.hist[i].append(p[i].copy()); del self.hist[i][:-30]
            self.side[i] = max(self.side[i] - DT, 0.0); self.cool[i] = max(self.cool[i] - DT, 0.0)
        for i in range(self.n):
            if self.cool[i] > 0 or len(self.hist[i]) < 30 or not np.isfinite(tg[i]).all():
                continue
            if follow and i == ld:
                continue
            far = np.linalg.norm(tg[i] - p[i]) > (2.5 if follow else 1.0)
            if not far or np.linalg.norm(self.hist[i][-1] - self.hist[i][0]) >= 0.2:
                continue
            grp = [(b.get("prio", 0.0), j) for j, q, _, b in inbox[i] if np.linalg.norm(q[:2] - p[i]) < 1.5]
            if not grp:
                continue
            others = [g[0] for g in grp]
            if self.prio[i] < min(others):                                 # lowest: step aside
                d = tg[i] - p[i]
                perp = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
                self.side_dir[i] = perp if self.rng.random() < 0.5 else -perp
                self.side[i] = 1.5
            elif self.prio[i] > max(others) and not follow:               # highest: give way (rotation)
                self.prio[i] = min(others) - 0.5
            self.cool[i] = 2.0
            self.hist[i] = []
