"""Privileged centralized expert for N robots.

  goals       Stage.targets() (Hungarian slot assignment for formation/gather, own goal for swap, deposit for
              patrol, leader waypoint / trail point 1 m behind the predecessor for follow);
  paths       geodesic distance field to each static target (C Dijkstra on the 0.2 m free grid); the preferred
              velocity points to the lowest-distance cell within 0.6 m;
  avoidance   sampling-based reciprocal velocity obstacles (ORCA-style): 50 candidate velocities, cost =
              deviation from the preferred velocity + 1/time-to-collision, responsibility 0.5 between peers,
              1.0 towards a higher-priority robot and 0.3 towards a lower one; walls by a look-ahead clearance test;
  yielding    a strict priority order; deadlock breaker: a robot that moves < 0.2 m in 2 s while > 1 m from its
              target (followers excluded) rotates the priorities of its group (itself + robots within 1.5 m) and
              the lowest-priority robot of the group sidesteps for 1.5 s;
  drives      world velocity -> body twist (diff: turn-then-go with v = |v| cos(e); omni: direct, slow re-heading).
"""
import math

import numpy as np

from .core import RADIUS

VMAX, WMAX, VMAX_LEADER = 0.5, 1.5, 0.35
HORIZON, R_NEIGH = 3.0, 3.0
STALL_TICKS, STALL_DISP, STALL_GOAL = 30, 0.2, 1.0


def _cands():
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    c = [np.zeros((1, 2))]
    for s in (0.3, 0.6, 1.0):
        c.append(s * VMAX * np.stack([np.cos(ang), np.sin(ang)], 1))
    return np.concatenate(c)


CANDS = _cands()


class Expert:
    def __init__(self, m, drives, rng):
        self.m, self.drives, self.rng = m, list(drives), rng
        self.n = len(drives)
        self.prio = rng.permutation(self.n).astype(float)          # higher value = higher priority
        self.fields = {}
        self.hist = [[] for _ in range(self.n)]
        self.side = np.zeros(self.n)                                # remaining sidestep time (s)
        self.side_dir = np.zeros((self.n, 2))
        self.cool = np.zeros(self.n)
        self.stall_events = 0

    def set_stage(self, stage):
        self.stage = stage
        self.fields = {}
        self.hist = [[] for _ in range(self.n)]
        if stage.t == "follow":                                   # column order = priority order (leader first)
            for k, i in enumerate(stage.chain):
                self.prio[i] = float(self.n - k)

    def _field(self, xy):
        key = (round(float(xy[0]), 1), round(float(xy[1]), 1))
        if key not in self.fields:
            if len(self.fields) > 64:
                self.fields.clear()
            self.fields[key] = self.m.distance_field(np.asarray(xy))
        return self.fields[key]

    def _pref(self, i, p, target, nav, vmax):
        d = target - p
        de = float(np.linalg.norm(d))
        if de < 0.06:
            return np.zeros(2)
        direction = d
        if nav is None and de > 2.0:
            nav = np.round(target)                    # moving target (follow): coarse 1 m key keeps the cache warm
        if nav is not None and de > 1.0:
            D = self._field(nav)
            r, c = self.m.cell(p)[0]
            H, W = self.m.shape
            r0, r1, c0, c1 = max(r - 3, 0), min(r + 4, H), max(c - 3, 0), min(c + 4, W)
            win = D[r0:r1, c0:c1]
            if np.isfinite(win).any():
                k = np.unravel_index(np.argmin(win), win.shape)
                q = self.m.xy([[r0 + k[0], c0 + k[1]]])[0]
                if np.linalg.norm(q - p) > 0.05:
                    direction = q - p
        u = direction / max(np.linalg.norm(direction), 1e-9)
        return u * vmax * min(1.0, de / 0.8)

    def command(self, pose, vel_body, dt):
        """Body twists [N, 3] and the targets used [N, 2]."""
        st = self.stage
        tg = st.targets(pose)
        p = pose[:, :2]
        c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
        vw = np.stack([c * vel_body[:, 0] - s * vel_body[:, 1], s * vel_body[:, 0] + c * vel_body[:, 1]], 1)
        navs = st.nav_points(pose)
        follower = np.zeros(self.n, bool)
        if st.t == "follow":
            follower[:] = True
            follower[st.leader] = False
        # stall detection and the deadlock breaker
        for i in range(self.n):
            self.hist[i].append(p[i].copy())
            self.hist[i] = self.hist[i][-STALL_TICKS:]
            self.side[i] = max(self.side[i] - dt, 0.0)
            self.cool[i] = max(self.cool[i] - dt, 0.0)
        for i in range(self.n):
            if self.cool[i] > 0 or len(self.hist[i]) < STALL_TICKS:
                continue
            if st.t == "follow" and i == st.leader and np.linalg.norm(p[st.chain[1]] - p[i]) >= 2.5:
                continue                                          # the leader is waiting on purpose
            if follower[i]:                                       # a follower is stuck if its predecessor left
                far = np.linalg.norm(p[st.pred[i]] - p[i]) > 2.5
            elif st.t == "patrol":
                far = np.linalg.norm(navs[i] - p[i]) > 1.5               # not yet within the visit radius
            else:
                far = np.linalg.norm(tg[i] - p[i]) > STALL_GOAL
            if far and np.linalg.norm(self.hist[i][-1] - self.hist[i][0]) < STALL_DISP:
                grp = [j for j in range(self.n) if np.linalg.norm(p[j] - p[i]) < 1.5]
                if len(grp) > 1 and st.t != "follow":
                    pr = self.prio[grp].copy()
                    self.prio[grp] = np.roll(pr, 1)
                low = grp[int(np.argmin(self.prio[grp]))]
                d = tg[low] - p[low]
                perp = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
                self.side_dir[low] = perp if self.rng.random() < 0.5 else -perp
                self.side[low] = 1.5
                for j in grp:
                    self.cool[j] = 2.0
                    self.hist[j] = []
                self.stall_events += 1
        # preferred velocities first, then "make way": a slow robot standing in front of a moving higher-priority
        # robot (within 1.5 m ahead, 0.6 m sideways) steps aside, away from that robot's line of motion
        vps, vms = [], []
        for i in range(self.n):
            vmax = VMAX
            if st.t == "follow" and i == st.leader:
                first = st.chain[1]
                vmax = VMAX_LEADER if np.linalg.norm(p[first] - p[i]) < 2.5 else 0.0    # stop: wait for the column
            vp = self._pref(i, p[i], tg[i], navs[i], vmax) if vmax > 0 else np.zeros(2)
            if self.side[i] > 0:
                vp = 0.6 * VMAX * self.side_dir[i]
            vps.append(vp); vms.append(vmax)
        vps = np.array(vps)
        for h in range(self.n):
            dh = tg[h] - p[h]
            sh = np.linalg.norm(dh)
            if sh < 0.3 or np.linalg.norm(vps[h]) < 1e-3:
                continue
            u = dh / sh                                            # towards h's target, even when h is slowing down
            for j in range(self.n):
                if j == h or self.prio[j] >= self.prio[h] or np.linalg.norm(vps[j]) > 0.15:
                    continue
                rel = p[j] - p[h]
                along, lat = rel @ u, u[0] * rel[1] - u[1] * rel[0]
                if 0 < along < 1.5 and abs(lat) < 0.6:
                    side = np.array([-u[1], u[0]]) * (1.0 if lat >= 0 else -1.0)
                    vps[j] = vps[j] + 0.35 * side
        out = np.zeros((self.n, 3), np.float32)
        for i in range(self.n):
            vmax, vp = vms[i], vps[i]
            v = self._avoid(i, p, vw, vp, vmax)
            out[i] = self._to_body(i, pose[i], v)
        return out, tg

    def _avoid(self, i, p, vw, vp, vmax):
        cand = np.concatenate([vp[None], CANDS * (vmax / VMAX)])
        cost = np.linalg.norm(cand - vp, axis=1)
        dj = p - p[i]
        dist = np.linalg.norm(dj, axis=1)
        nb = [j for j in range(self.n) if j != i and dist[j] < R_NEIGH]
        if nb:
            pen = np.zeros(len(cand))
            rr = 2 * RADIUS + 0.12
            for j in nb:
                resp = 1.0 if self.prio[j] > self.prio[i] else 0.5 if self.prio[j] == self.prio[i] else 0.3
                vrel = (cand - vw[i]) / resp + vw[i] - vw[j]                  # [C, 2]
                pij = dj[j]
                a = (vrel * vrel).sum(1)
                b = (vrel * pij).sum(1)
                cc = pij @ pij - rr * rr
                if cc <= 0:
                    ttc = np.where(b > 0, 1e-3, np.inf)                       # overlapping: moving closer is worst
                else:
                    disc = b * b - a * cc
                    ttc = np.where((disc > 0) & (b > 0), (b - np.sqrt(np.maximum(disc, 0))) / np.maximum(a, 1e-9), np.inf)
                pen = np.maximum(pen, np.where(ttc < HORIZON, 1.0 / np.maximum(ttc, 1e-3), 0.0))
            cost = cost + 0.6 * pen
        ahead = p[i] + cand * 0.6
        clr = self.m.clearance(ahead)
        cost = cost + np.where(clr < RADIUS + 0.05, 5.0, 0.0)
        return cand[int(np.argmin(cost))]

    def _to_body(self, i, pose, v):
        sp = float(np.linalg.norm(v))
        th = float(pose[2])
        if sp < 0.02:
            return np.zeros(3, np.float32)
        phi = math.atan2(v[1], v[0])
        e = (phi - th + math.pi) % (2 * math.pi) - math.pi
        if self.drives[i] == "diff":
            w = float(np.clip(2.5 * e, -WMAX, WMAX))
            vx = sp * max(math.cos(e), 0.0) if abs(e) < math.pi / 2 else 0.0
            return np.array([vx, 0.0, w], np.float32)
        c, s = math.cos(th), math.sin(th)
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], float(np.clip(1.0 * e, -1.0, 1.0))], np.float32)
