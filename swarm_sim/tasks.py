"""The six SWARM tasks for teams of N = 5..10 robots: mission sampling, per-robot targets, observable anchor,
instruction text, phase label and success test (pure logic, no rendering).

Same semantics as SwarmVLA datagen/tasks.py, generalised to N:
  formation  line (world x) / column (world y) / circle / wedge / 2-row grid at a deposit or at the team centroid.
             Slot assignment (SWARM_SLOTS, recorded in every episode's meta):
               'auction'   (default) greedy sequential auction on the geodesic costs at the start of the stage:
                           repeatedly the cheapest free (robot, slot) pair is claimed. Computable by every robot from
                           one flooded round of start poses; each robot's anchor is ITS slot (kind 2).
               'hungarian' (upper bound) centralised optimal assignment, anchor = own slot (kind 2).
               'shared'    Hungarian for the expert only; the anchor is the shared point (kind 1), so the
                           policy never sees which slot is its own.
  gather     a ring ("at") or a half ring ("next to") of N spots around a deposit; same split problem.
  follow     one leader (named by its colour) patrols two deposits; the others form a column behind it.
  swap       every robot goes to the start of another (derangement); 30 % antipodal circle swaps.
  patrol     the team patrols 2-3 deposits; robot i starts at waypoint i mod W (spread along the route).
  sequence   two of the above chained; switch when the first is done or after 30 s.
Anchor (what the policy receives from the mission): kind 0 none, 1 shared (deposit / centroid, 'shared' slots),
2 own (goal or next waypoint), as body-frame (dx, dy) clipped to 5 m.
Success never depends on the expert's assignment (slots are matched with the Hungarian algorithm at test time).
"""
import math
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

from .worlds import DEPOSITS

TASKS = ("formation", "gather", "follow", "swap", "patrol", "sequence")
SHAPES = ("line", "column", "circle", "wedge", "grid")
COLOURS = ("red", "green", "yellow", "blue", "orange", "purple", "cyan", "magenta", "lime", "teal")  # core.PALETTE
PHASES = ("move", "settle", "yield", "follow")
ANCHOR_NONE, ANCHOR_SHARED, ANCHOR_OWN = 0, 1, 2
SLOT_TOL, GOAL_TOL, VISIT_R, APPROACH_R = 0.35, 0.35, 1.5, 1.1
FOLLOW_GAP, FOLLOW_OK = 1.0, 2.2
SLOT_MODES = ("auction", "hungarian", "shared")
SLOT_MODE = os.environ.get("SWARM_SLOTS", "auction")
assert SLOT_MODE in SLOT_MODES, f"SWARM_SLOTS={SLOT_MODE!r} not in {SLOT_MODES}"


def auction(cost):
    """Greedy sequential auction: claim the cheapest free (robot, slot) pair until every robot has a slot.
    Deterministic (ties by index), so every robot computes the same result from the same flooded costs."""
    C = np.array(cost, float)
    n = C.shape[0]
    col = np.full(n, -1, int)
    for _ in range(n):
        r, c = np.unravel_index(int(np.argmin(C)), C.shape)
        col[r] = c
        C[r, :] = np.inf
        C[:, c] = np.inf
    return col


def time_limit(task, n):
    base = 60.0 + 4.0 * n
    return 2 * base if task == "sequence" else base


# --------------------------------------------------------------------------------------------- shapes
def shape_offsets(shape, n, s):
    if shape == "line":
        return np.array([[(i - (n - 1) / 2) * s, 0.0] for i in range(n)])
    if shape == "column":
        return np.array([[0.0, (i - (n - 1) / 2) * s] for i in range(n)])
    if shape == "circle":
        r = max(s / (2 * math.sin(math.pi / n)), 1.0)
        return np.array([[r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)] for i in range(n)])
    if shape == "wedge":
        pts = [[0.0, 0.0]]
        for k in range(1, n):
            row, side = (k + 1) // 2, (1 if k % 2 else -1)
            pts.append([side * row * s * 0.7071, -row * s * 0.7071])
        p = np.array(pts)
        return p - p.mean(0)
    if shape == "grid":
        cols = math.ceil(n / 2)
        p = np.array([[(i % cols - (cols - 1) / 2) * s, (i // cols - 0.5) * s] for i in range(n)])
        return p
    raise ValueError(shape)


def _ok_slots(m, pts, clearance=0.45):
    return bool(m.is_free(pts, clearance).all())


# --------------------------------------------------------------------------------------------- sampling
def sample_mission(rng, n, deposits, m, starts, task=None, allow_seq=True):
    """Return a mission dict valid for this map/start configuration, or None."""
    task = task or rng.choice(TASKS if allow_seq else TASKS[:-1])
    nd = len(deposits)
    if task == "formation":
        shape = str(rng.choice(SHAPES))
        s = float(rng.choice([1.0, 1.2, 1.4]))
        off = shape_offsets(shape, n, s)
        if rng.random() < 0.5:
            c = starts.mean(0)
            for _ in range(30):
                if _ok_slots(m, c + off):
                    return dict(type="formation", shape=shape, spacing=s, anchor=dict(kind="centroid"),
                                center=c.tolist(), slots=(c + off).tolist())
                c = starts.mean(0) + rng.normal(0, 1.5, 2)
            return None
        d = int(rng.integers(nd))
        dp = np.array(deposits[d][:2])
        if shape == "circle":
            cands = [dp]
        else:
            ext = np.abs(off).max(0) + 1.0
            cands = [dp + np.array(v) for v in ([ext[0] + 0.3, 0], [-ext[0] - 0.3, 0], [0, ext[1] + 0.3], [0, -ext[1] - 0.3])]
            rng.shuffle(cands)
        for c in cands:
            if _ok_slots(m, c + off):
                return dict(type="formation", shape=shape, spacing=s, anchor=dict(kind="deposit", idx=d),
                            center=np.asarray(c).tolist(), slots=(np.asarray(c) + off).tolist())
        return None
    if task == "gather":
        d = int(rng.integers(nd))
        dp = np.array(deposits[d][:2])
        rel = str(rng.choice(["at", "next_to"]))
        if rel == "at":
            r = max(0.9, 0.85 / (2 * math.sin(math.pi / n)))
            a0 = rng.uniform(0, 2 * math.pi)
            ang = a0 + 2 * math.pi * np.arange(n) / n
        else:
            r = max(1.2, 0.85 * n / math.pi)
            a0 = rng.uniform(0, 2 * math.pi)
            ang = a0 + math.pi * (np.arange(n) + 0.5) / n
        slots = dp + r * np.stack([np.cos(ang), np.sin(ang)], 1)
        if not _ok_slots(m, slots):
            return None
        return dict(type="gather", deposit=d, relation=rel, slots=slots.tolist())
    if task == "follow":
        leader = int(rng.integers(n))
        wps = [int(x) for x in rng.choice(nd, 2, replace=False)]
        return dict(type="follow", leader=leader, waypoints=wps)
    if task == "swap":
        perm = np.arange(n)
        while (perm == np.arange(n)).any():
            perm = rng.permutation(n)
        return dict(type="swap", perm=perm.tolist(), goals=starts[perm].tolist())
    if task == "patrol":
        k = int(rng.integers(2, nd + 1))
        wps = [int(x) for x in rng.choice(nd, k, replace=False)]
        return dict(type="patrol", waypoints=wps)
    if task == "sequence":
        a = sample_mission(rng, n, deposits, m, starts, allow_seq=False)
        if a is None:
            return None
        # the second step is instantiated when the first ends (its slots depend on where the team is then)
        b_task = str(rng.choice([t for t in TASKS[:-1] if t != "swap"]))
        return dict(type="sequence", steps=[a, dict(type=b_task)], switch=str(rng.choice(["done", "30"])))
    raise ValueError(task)


def antipodal_starts(m, rng, n, tries=200):
    """Starts on a circle for the antipodal swap (goals are the opposite points)."""
    r = max(2.0, 1.25 / (2 * math.sin(math.pi / n)))
    for _ in range(tries):
        c = m.sample(1, rng, clearance=r + 0.8)
        if c is None:
            return None
        a0 = rng.uniform(0, 2 * math.pi)
        ang = a0 + 2 * math.pi * np.arange(n) / n
        p = c[0] + r * np.stack([np.cos(ang), np.sin(ang)], 1)
        if _ok_slots(m, p):
            return p
    return None


# --------------------------------------------------------------------------------------------- instructions
def instruction(mis, robot, deposits):
    dep = lambda i: DEPOSITS[i][0]
    t = mis["type"]
    if t == "formation":
        where = "around the team centre" if mis["anchor"]["kind"] == "centroid" else f"next to the {dep(mis['anchor']['idx'])} deposit"
        if mis["shape"] == "circle" and mis["anchor"]["kind"] == "deposit":
            where = f"around the {dep(mis['anchor']['idx'])} deposit"
        return f"form a {mis['shape']} {where}"
    if t == "gather":
        return f"gather {'at' if mis['relation'] == 'at' else 'next to'} the {dep(mis['deposit'])} deposit"
    if t == "follow":
        if robot == mis["leader"]:
            a, b = mis["waypoints"]
            return f"lead the team from the {dep(a)} deposit to the {dep(b)} deposit"
        return f"follow the {COLOURS[mis['leader']]} robot in a column"
    if t == "swap":
        return "swap places with your teammates"
    if t == "patrol":
        return "patrol the " + " and ".join(dep(i) for i in mis["waypoints"]) + " deposits as a team"
    raise ValueError(t)


def vocabulary():
    """Every word the templates can produce (fixed order, index 0 = padding, 1 = unknown)."""
    words = set("form a around the team centre next to deposit gather at lead from follow robot in column "
                "swap places with your teammates patrol and as".split())
    words |= set(SHAPES) | set(COLOURS) | {d for d, _ in DEPOSITS}
    return ["<pad>", "<unk>"] + sorted(words)


def encode(text, vocab_idx, max_words=16):
    ids = [vocab_idx.get(w, 1) for w in text.split()][:max_words]
    return ids + [0] * (max_words - len(ids))


# --------------------------------------------------------------------------------------------- runtime stage
class Stage:
    """A running (non-sequence) mission: targets, anchors, phases and completion for the current state."""

    def __init__(self, mis, deposits, pose0, rng, cost=None):
        self.mis, self.deposits = mis, deposits
        self.t = mis["type"]
        n = len(pose0)
        self.n = n
        self.dep = np.array([d[:2] for d in deposits])
        if self.t in ("formation", "gather"):
            self.slots = np.asarray(mis["slots"])
            if cost is None:                                          # geodesic costs when the map is known
                cost = np.linalg.norm(pose0[:, None, :2] - self.slots[None], axis=-1)
            self.slot_mode = SLOT_MODE
            self.assign = auction(cost) if SLOT_MODE == "auction" else linear_sum_assignment(cost)[1]
            self.shared = self.dep[mis["deposit"]] if self.t == "gather" else (
                self.dep[mis["anchor"]["idx"]] if mis["anchor"]["kind"] == "deposit" else np.asarray(mis["center"]))
        elif self.t == "swap":
            self.goals = np.asarray(mis["goals"])
        elif self.t == "patrol":
            W = len(mis["waypoints"])
            self.route = [[mis["waypoints"][(i + k) % W] for k in range(W)] for i in range(n)]
            self.wp_k = np.zeros(n, int)
        elif self.t == "follow":
            self.leader = mis["leader"]
            self.wp_k = 0
            others = [i for i in range(n) if i != self.leader]
            d = np.linalg.norm(pose0[others, :2] - pose0[self.leader, :2], axis=1)
            self.chain = [self.leader] + [others[i] for i in np.argsort(d)]     # expert's column order
            self.pred = {self.chain[k]: self.chain[k - 1] for k in range(1, n)}
            self.trail = {i: [pose0[i, :2].copy()] for i in range(n)}
            self.trail_arc = {i: [0.0] for i in range(n)}            # absolute arc length of each trail point
            self.s_ptr = {i: 0.0 for i in range(n)}                    # monotone progress along the predecessor trail
        self.done_flag = False

    # targets for the expert (world xy per robot) ------------------------------------------------
    def targets(self, pose):
        if self.t in ("formation", "gather"):
            return self.slots[self.assign]
        if self.t == "swap":
            return self.goals
        if self.t == "patrol":
            out = np.zeros((self.n, 2))
            for i in range(self.n):
                k = min(self.wp_k[i], len(self.route[i]) - 1)
                out[i] = self._approach(self.dep[self.route[i][k]], pose[i, :2])
            return out
        if self.t == "follow":
            out = np.zeros((self.n, 2))
            out[self.leader] = self._approach(self.dep[self.mis["waypoints"][min(self.wp_k, 1)]], pose[self.leader, :2])
            for i, p in self.pred.items():
                out[i] = self._pursuit(i, p, pose)
            return out

    def _pursuit(self, i, j, pose, look=0.8):
        """Pure pursuit along the predecessor's trail with a MONOTONE progress pointer (loops in the trail, e.g.
        where the predecessor turned on the spot, cannot trap the follower). The target is `look` metres ahead of
        the pointer, but never closer than FOLLOW_GAP (arc length) to the predecessor."""
        last = self.trail[j][-1]
        tr = np.asarray(self.trail[j] + [pose[j, :2]])
        arc = np.asarray(self.trail_arc[j] + [self.trail_arc[j][-1] + float(np.linalg.norm(pose[j, :2] - last))])
        sp = self.s_ptr[i]
        win = (arc >= sp - 0.2) & (arc <= sp + 3.0)
        if not win.any():
            win = arc >= sp - 0.2
        if win.any():
            idx = np.where(win)[0]
            k = idx[int(np.argmin(np.linalg.norm(tr[idx] - pose[i, :2], axis=1)))]
            if np.linalg.norm(tr[k] - pose[i, :2]) < 1.5:
                self.s_ptr[i] = sp = max(sp, float(arc[k]))
        s = min(sp + look, max(arc[-1] - FOLLOW_GAP, arc[0]))
        s = max(s, arc[0])
        m = int(np.searchsorted(arc, s))
        if m <= 0:
            return tr[0]
        if m >= len(tr):
            return tr[-1]
        f = (s - arc[m - 1]) / max(arc[m] - arc[m - 1], 1e-9)
        return tr[m - 1] + f * (tr[m] - tr[m - 1])

    @staticmethod
    def _approach(dp, p, r=APPROACH_R):
        """Point at r metres from a deposit, on the robot's side (deposits are obstacles)."""
        d = p - dp
        return dp + d / max(np.linalg.norm(d), 1e-9) * r

    def nav_points(self, pose):
        """Static points used for the geodesic fields (None = pursue the target directly)."""
        out = [None] * self.n
        for i in range(self.n):
            if self.t in ("formation", "gather"):
                out[i] = self.slots[self.assign[i]]
            elif self.t == "swap":
                out[i] = self.goals[i]
            elif self.t == "patrol":
                out[i] = self.dep[self.route[i][min(self.wp_k[i], len(self.route[i]) - 1)]]
            elif self.t == "follow" and i == self.leader:
                out[i] = self.dep[self.mis["waypoints"][min(self.wp_k, 1)]]
        return out

    def _trail_point(self, j, back, pose):
        tr = self.trail[j] + [pose[j, :2]]
        acc, prev = 0.0, tr[-1]
        for q in reversed(tr[:-1]):
            seg = np.linalg.norm(prev - q)
            if acc + seg >= back:
                return prev + (q - prev) * ((back - acc) / max(seg, 1e-9))
            acc += seg
            prev = q
        return tr[0]

    def is_deposit_target(self):
        return self.t in ("patrol",) or self.t == "follow"

    # bookkeeping each tick ---------------------------------------------------------------------
    def update(self, pose):
        if self.t == "patrol":
            for i in range(self.n):
                if self.wp_k[i] < len(self.route[i]):
                    if np.linalg.norm(pose[i, :2] - self.dep[self.route[i][self.wp_k[i]]]) < VISIT_R:
                        self.wp_k[i] += 1
        if self.t == "follow":
            for i in range(self.n):
                step = float(np.linalg.norm(self.trail[i][-1] - pose[i, :2]))
                if step > 0.1:
                    self.trail[i].append(pose[i, :2].copy())
                    self.trail_arc[i].append(self.trail_arc[i][-1] + step)
                    self.trail[i] = self.trail[i][-800:]
                    self.trail_arc[i] = self.trail_arc[i][-800:]
            if self.wp_k < 2 and np.linalg.norm(pose[self.leader, :2] - self.dep[self.mis["waypoints"][self.wp_k]]) < VISIT_R:
                self.wp_k += 1

    def done(self, pose):
        p = pose[:, :2]
        if self.t in ("formation", "gather"):
            cost = np.linalg.norm(p[:, None] - self.slots[None], axis=-1)
            r, c = linear_sum_assignment(cost)
            return bool((cost[r, c] < SLOT_TOL).all())
        if self.t == "swap":
            return bool((np.linalg.norm(p - self.goals, axis=1) < GOAL_TOL).all())
        if self.t == "patrol":
            return bool(all(self.wp_k[i] >= len(self.route[i]) for i in range(self.n)))
        if self.t == "follow":
            if self.wp_k < 2:
                return False
            # a column: every follower close to SOME robot that is closer to the leader (order-free)
            dl = np.linalg.norm(p - p[self.leader], axis=1)
            for i in range(self.n):
                if i == self.leader:
                    continue
                ahead = [j for j in range(self.n) if j != i and dl[j] < dl[i]]
                if min(np.linalg.norm(p[i] - p[j]) for j in ahead) > FOLLOW_OK:
                    return False
            return True

    def progress(self, pose):
        """Fraction of robots whose own part is satisfied (partial credit)."""
        p = pose[:, :2]
        if self.t in ("formation", "gather"):
            cost = np.linalg.norm(p[:, None] - self.slots[None], axis=-1)
            r, c = linear_sum_assignment(cost)
            return float((cost[r, c] < SLOT_TOL).mean())
        if self.t == "swap":
            return float((np.linalg.norm(p - self.goals, axis=1) < GOAL_TOL).mean())
        if self.t == "patrol":
            return float(np.mean([min(self.wp_k[i], len(self.route[i])) / len(self.route[i]) for i in range(self.n)]))
        if self.t == "follow":
            return float(self.wp_k / 2)

    # observation-side quantities ---------------------------------------------------------------
    def anchor(self, pose, clip=5.0):
        """[N, 3]: body-frame dx, dy (clipped) and kind."""
        out = np.zeros((self.n, 3), np.float32)
        for i in range(self.n):
            if self.t in ("formation", "gather"):
                if self.slot_mode == "shared":
                    a, kind = self.shared, ANCHOR_SHARED
                else:
                    a, kind = self.slots[self.assign[i]], ANCHOR_OWN
            elif self.t == "swap":
                a, kind = self.goals[i], ANCHOR_OWN
            elif self.t == "patrol":
                k = min(self.wp_k[i], len(self.route[i]) - 1)
                a, kind = self.dep[self.route[i][k]], ANCHOR_OWN
            else:
                if i == self.leader:
                    a, kind = self.dep[self.mis["waypoints"][min(self.wp_k, 1)]], ANCHOR_OWN
                else:
                    out[i] = (0, 0, ANCHOR_NONE)
                    continue
            d = a - pose[i, :2]
            c, s = math.cos(pose[i, 2]), math.sin(pose[i, 2])
            b = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
            nrm = np.linalg.norm(b)
            if nrm > clip:
                b *= clip / nrm
            out[i] = (b[0], b[1], kind)
        return out

    def phase(self, pose, speed, targets):
        ph = np.zeros(self.n, np.int8)
        for i in range(self.n):
            if self.t == "follow" and i != self.leader:
                ph[i] = 3
                continue
            d = np.linalg.norm(targets[i] - pose[i, :2])
            if self.t == "patrol":
                d = max(d - VISIT_R + 0.5, 0.0)
            ph[i] = 1 if d < 0.6 else (2 if (d > 1.0 and speed[i] < 0.04) else 0)
        return ph
