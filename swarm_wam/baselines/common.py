"""Shared, decentralized information interface for the baselines (identical to what sWArM may use).

Radio: every tick each robot posts its state (pose, world velocity) and a small broadcast dict; a robot reads, at
the next tick, the posts of the K <= 6 teammates nearest to it within 5 m at sending time. One-tick delay, no
drops (sWArM is evaluated without drops too).
Goals: `own_goals` is the robot's own world goal for the current stage, the same quantity sWArM's anchor and route
hint are computed from (swarm_wam.route.stage_goals); nan for followers. `leader_of` is the leader named in the
follow instruction ("follow the magenta robot"). Nothing else of the mission state is read.
"""
import numpy as np

from swarm_sim.tasks import APPROACH_R
from swarm_wam.route import stage_goals

K, R_COMM = 6, 5.0


def world_vel(pose, vel_body):
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    return np.stack([c * vel_body[:, 0] - s * vel_body[:, 1], s * vel_body[:, 0] + c * vel_body[:, 1]], 1)


class Radio:
    def __init__(self, n):
        self.n = n
        self.posts = None                        # previous tick: (pose [n,3], vel [n,2], [dict] * n)

    def post(self, pose, vel_w, bcast):
        self.posts = (pose.copy(), vel_w.copy(), [dict(b) for b in bcast])

    def inbox(self, i):
        """[(j, pose_j, vel_j, bcast_j)] heard by robot i (positions at sending time decide range and order)."""
        if self.posts is None:
            return []
        P, V, B = self.posts
        d = np.linalg.norm(P[:, :2] - P[i, :2], axis=1)
        d[i] = np.inf
        return [(int(j), P[j], V[j], B[j]) for j in np.argsort(d)[:K] if d[j] < R_COMM]


def own_goals(ep):
    return stage_goals(ep.stage)


def leader_of(ep):
    return ep.stage.leader if ep.stage.t == "follow" else None


def deposit_goal(ep):
    """True when the own goal is a deposit (an obstacle): the robot aims at a point APPROACH_R from it."""
    return ep.stage.t in ("patrol", "follow")


def approach(goal, p, r=APPROACH_R):
    d = p - goal
    return goal + d / max(np.linalg.norm(d), 1e-9) * r


def to_body(pose, v, diff):
    """World velocity [2] -> body twist [3] (the expert's conversion: diff turn-then-go, omni direct)."""
    import math
    sp = float(np.linalg.norm(v))
    if sp < 0.02:
        return np.zeros(3, np.float32)
    th = float(pose[2])
    e = (math.atan2(v[1], v[0]) - th + math.pi) % (2 * math.pi) - math.pi
    if diff:
        w = float(np.clip(2.5 * e, -1.5, 1.5))
        vx = sp * max(math.cos(e), 0.0) if abs(e) < math.pi / 2 else 0.0
        return np.array([vx, 0.0, w], np.float32)
    c, s = math.cos(th), math.sin(th)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], float(np.clip(1.0 * e, -1.0, 1.0))], np.float32)


class FollowChain:
    """Decentralized column for follow (same rule as the ORCA baselines): the leader has rank 0; a follower takes
    as predecessor the heard robot with the lowest broadcast rank and aims FOLLOW_GAP behind it along the
    predecessor's heard trail; with no ranked robot in range it approaches the nearest heard robot."""

    def __init__(self, n, leader):
        self.n, self.leader = n, leader
        self.rank = np.full(n, np.inf)
        if leader is not None:
            self.rank[leader] = 0.0
        self.trail = [dict() for _ in range(n)]

    def target(self, i, p, inbox, ranks_heard):
        from swarm_sim.tasks import FOLLOW_GAP
        for j, q, _, _ in inbox:
            tr = self.trail[i].setdefault(j, [q[:2].copy()])
            if np.linalg.norm(tr[-1] - q[:2]) > 0.1:
                tr.append(q[:2].copy()); del tr[:-400]
        ranked = [(ranks_heard.get(j, np.inf), float(np.linalg.norm(q[:2] - p)), j) for j, q, _, _ in inbox]
        ranked = [r for r in ranked if np.isfinite(r[0])]
        if ranked:
            rk, _, j = min(ranked)
            self.rank[i] = rk + 1
            return self._trail_point(self.trail[i][j], FOLLOW_GAP)
        if inbox:
            q = inbox[0][1][:2]
            return q if np.linalg.norm(q - p) > 1.2 else p.copy()
        return p.copy()

    @staticmethod
    def _trail_point(tr, back):
        acc, prev = 0.0, tr[-1]
        for q in reversed(tr[:-1]):
            seg = float(np.linalg.norm(prev - q))
            if acc + seg >= back:
                return prev + (q - prev) * ((back - acc) / max(seg, 1e-9))
            acc += seg; prev = q
        return tr[0]


def decentral_targets(ep, pose, inbox, chain, ranks_heard):
    """Per-robot target the robot can compute itself: own goal (approach point for deposits) or the follow-chain
    point for followers. -> targets [n, 2], goal-known mask [n]."""
    goals = own_goals(ep)
    dep = deposit_goal(ep)
    n = len(pose)
    tg = np.zeros((n, 2)); has = np.zeros(n, bool)
    for i in range(n):
        p = pose[i, :2]
        if np.isfinite(goals[i]).all():
            tg[i] = approach(goals[i], p) if dep else goals[i]; has[i] = True
        elif chain is not None:
            tg[i] = chain.target(i, p, inbox[i], ranks_heard[i]); has[i] = True
        else:
            tg[i] = p
    return tg, has
