"""Route hint: where the shortest path on the STATIC map (walls + deposits, no robots) from a robot to its own goal
goes next. Decentralised (each robot only needs the map and its own goal, as a navigation global planner) and
it says nothing about the teammates.

  hint [3] = body-frame vector to the point LOOK metres ahead along the geodesic path (/ LOOK), and the remaining
             geodesic distance / 20 (clipped at 1.5); zeros when the robot has no own goal (follow: followers).

Training data: `precompute` replays the mission stages over a recorded episode to recover every robot's world goal
per tick (checked against the recorded anchor), and stores the hints next to the episode as <file>.route.npy
(float16 [T, n, 3]).
  python -m swarm_wam.route data/expert ... --shard 0 --shards 4
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

LOOK, DSCALE = 2.0, 20.0
_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class RouteField:
    """Geodesic field to one goal + a 'LOOK metres downhill' pointer for every cell."""

    def __init__(self, m, goal):
        from swarm_sim.worlds import RES
        self.m = m
        D = m.distance_field(np.asarray(goal, float))
        H, W = D.shape
        Dp = np.pad(D, 1, constant_values=np.inf)
        best = D.copy()
        nr, nc = np.repeat(np.arange(H)[:, None], W, 1), np.repeat(np.arange(W)[None], H, 0)
        r0, c0 = nr.copy(), nc.copy()
        for dr, dc in _NB:                                        # steepest descent neighbour
            v = Dp[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]
            better = v < best
            best = np.where(better, v, best)
            nr = np.where(better, r0 + dr, nr); nc = np.where(better, c0 + dc, nc)
        pr, pc = r0.copy(), c0.copy()
        for _ in range(int(round(LOOK / RES))):                   # follow the pointer ~LOOK m (more on diagonals)
            pr, pc = nr[pr, pc], nc[pr, pc]
        self.D, self.pr, self.pc, self.goal = D, pr, pc, np.asarray(goal, float)

    def query(self, xy):
        """xy [k, 2] -> lookahead world points [k, 2] and geodesic distances [k] (nan if unreachable)."""
        m, D = self.m, self.D
        H, W = D.shape
        rc = m.cell(xy)
        out = np.full((len(rc), 2), np.nan); dist = np.full(len(rc), np.nan)
        for k, (r, c) in enumerate(rc):
            best = None
            for w in (0, 1, 2, 4):                                # the robot's own cell may be inside the inflation
                r_lo, r_hi, c_lo, c_hi = max(r - w, 0), min(r + w + 1, H), max(c - w, 0), min(c + w + 1, W)
                if r_lo >= r_hi or c_lo >= c_hi:
                    continue
                blk = D[r_lo:r_hi, c_lo:c_hi]
                if np.isfinite(blk).any():
                    a = np.unravel_index(int(np.argmin(blk)), blk.shape)
                    best = (r_lo + a[0], c_lo + a[1]); break
            if best is None:
                continue
            d = float(D[best])
            dist[k] = d
            out[k] = self.goal if d <= LOOK else m.xy(np.array([[self.pr[best], self.pc[best]]]))[0]
        return out, dist


class RouteHints:
    """Per-episode cache of fields (one per distinct goal)."""

    def __init__(self, m):
        self.m, self.f = m, {}

    def __call__(self, goals, pose):
        """goals [n, 2] world (nan = no own goal), pose [n, 3] -> hints [n, 3] float32."""
        out = np.zeros((len(pose), 3), np.float32)
        for i, g in enumerate(goals):
            if not np.isfinite(g).all():
                continue
            key = (round(float(g[0]), 2), round(float(g[1]), 2))
            if key not in self.f:
                self.f[key] = RouteField(self.m, g)
            p, d = self.f[key].query(pose[i:i + 1, :2])
            if not np.isfinite(d[0]):
                continue
            v = p[0] - pose[i, :2]
            c, s = math.cos(pose[i, 2]), math.sin(pose[i, 2])
            out[i] = ((c * v[0] + s * v[1]) / LOOK, (-s * v[0] + c * v[1]) / LOOK, min(d[0] / DSCALE, 1.5))
        return out


def stage_goals(stage):
    """World goal of every robot for the current stage (the anchor's target), nan when it has none."""
    g = np.full((stage.n, 2), np.nan)
    for i in range(stage.n):
        if stage.t in ("formation", "gather"):
            g[i] = stage.shared if stage.slot_mode == "shared" else stage.slots[stage.assign[i]]
        elif stage.t == "swap":
            g[i] = stage.goals[i]
        elif stage.t == "patrol":
            g[i] = stage.dep[stage.route[i][min(stage.wp_k[i], len(stage.route[i]) - 1)]]
        elif i == stage.leader:
            g[i] = stage.dep[stage.mis["waypoints"][min(stage.wp_k, 1)]]
    return g


def replay_goals(meta, arr):
    """Recover the per-tick world goals [T, n, 2] of a recorded episode by replaying its stages."""
    from swarm_sim.episode import geo_cost, get_map
    from swarm_sim.tasks import Stage
    spec = meta["spec"]
    deps = [(x, y, h, tuple(c)) for x, y, h, c in spec["deposits"]]
    m = get_map(spec["world"]).with_deposits(deps)
    mis = spec["mission"]
    steps = mis["steps"] if mis["type"] == "sequence" else [mis]
    pose, sid = arr["pose"], arr["stage"]
    T, n = pose.shape[:2]
    G = np.full((T, n, 2), np.nan)
    st, k_cur = None, -1
    for t in range(T):
        k = int(sid[t])
        if k != k_cur:
            ms = steps[k]
            cost = geo_cost(m, pose[t, :, :2], np.asarray(ms["slots"])) if ms["type"] in ("formation", "gather") else None
            st, k_cur = Stage(ms, deps, pose[t].astype(np.float64), None, cost=cost), k
        st.update(pose[t])
        G[t] = stage_goals(st)
    return G, m


def anchor_check(G, arr, clip=5.0):
    """Max error (m) between the anchor recomputed from the recovered goals and the recorded one."""
    pose, an = arr["pose"], arr["anchor"].astype(np.float64)
    d = G - pose[..., :2]
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    b = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)
    nrm = np.linalg.norm(b, axis=-1, keepdims=True)
    b = np.where(nrm > clip, b * clip / np.maximum(nrm, 1e-9), b)
    ok = np.isfinite(b).all(-1) & (an[..., 2] != 0)          # kind 0 = no anchor
    return float(np.abs(b[ok] - an[..., :2][ok]).max()) if ok.any() else 0.0


def precompute(files, force=False):
    for f in files:
        out = Path(str(f) + ".route.npy")
        if out.exists() and not force:
            continue
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        arr = {k: z[k] for k in ("pose", "stage", "anchor")}
        arr["pose"] = arr["pose"].astype(np.float64)
        G, m = replay_goals(meta, arr)
        err = anchor_check(G, arr)
        if err > 0.05:
            print(f"WARN {f}: goal replay differs from the recorded anchor by {err:.3f} m", flush=True)
        rh = RouteHints(m)
        R = np.stack([rh(G[t], arr["pose"][t]) for t in range(len(G))]).astype(np.float16)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, R); tmp.rename(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    files = sorted(f for d in a.dirs for f in glob.glob(f"{d}/**/*.npz", recursive=True))[a.shard::a.shards]
    precompute(files[:a.limit] if a.limit else files, a.force)


if __name__ == "__main__":
    main()
