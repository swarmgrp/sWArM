"""sWArM-Sim core: N simple disc robots on the SWARM world maps, vectorised in NumPy.

Robots are discs (radius 0.18 m) with either differential ("diff") or holonomic ("omni") kinematics, driven by
body twists (vx, vy, wz) with acceleration limits. Sensors, all rendered by one vectorised ray caster against the
world polygons (SwarmVLA src/swarm_worlds/maps/*_vector.yaml) and the other robots:
  * camera: 64 x 48 RGB, 90 deg FOV, 2.5D (each image column is one ray; height of the hit from its distance;
    colour from the hit: wall grey / deposit colour / robot colour band), shaded by distance;
  * range ring: 16 beams, 360 deg, 6 m.
Collisions: robot-robot and robot-wall overlaps are counted and resolved by pushing back (no wheel physics).
"""
import math
from pathlib import Path

import numpy as np

RADIUS = 0.18
CAM_W, CAM_H, FOV, CAM_RANGE = 64, 48, math.radians(90), 8.0
RING, RING_RANGE = 16, 6.0
WALL_H, ROBOT_H, DEP_H = 1.2, 0.35, 0.25
DT = 1 / 15
PALETTE = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [0, 128, 128]], np.uint8)


def load_world(name, maps_dir=None):
    import yaml
    import os
    maps_dir = Path(maps_dir or os.environ.get("SWARM_MAPS") or
                    Path(__file__).resolve().parent / "maps")
    w = yaml.safe_load((maps_dir / f"{name}_vector.yaml").read_text())
    segs = []
    for ob in w["obstacles"]:
        for ring in [ob["outer"]] + list(ob.get("holes") or []):
            p = np.asarray(ring, np.float32)
            segs.append(np.concatenate([p, np.roll(p, -1, 0)], 1))
    return dict(name=name, extent=np.asarray(w["extent"], np.float32), segs=np.concatenate(segs))


class World:
    def __init__(self, world, n, drives, deposits, seed=0):
        self.w, self.n = world, n
        self.rng = np.random.default_rng(seed)
        self.omni = np.array([d == "omni" for d in drives])
        self.pose = np.zeros((n, 3), np.float32)
        self.vel = np.zeros((n, 3), np.float32)
        self.deposits = deposits                      # list of (x, y, half_size, rgb)
        dseg, dcol = [], []
        for x, y, h, c in deposits:                   # deposits are rendered as low coloured squares
            q = np.array([[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]], np.float32)
            dseg.append(np.concatenate([q, np.roll(q, -1, 0)], 1))
            dcol += [c] * 4
        self.segs = np.concatenate([world["segs"]] + dseg).astype(np.float32)
        self.seg_col = np.concatenate([np.full((len(world["segs"]), 3), 150, np.uint8), np.asarray(dcol, np.uint8).reshape(-1, 3)])
        self.seg_h = np.concatenate([np.full(len(world["segs"]), WALL_H), np.full(4 * len(deposits), DEP_H)])
        self.collisions = 0
        self.contact = np.zeros(n, bool)          # robot touched a robot or a wall during the last step
        self.onsets = 0                           # collision events (contact onsets per robot)

    # ------------------------------------------------------------------ dynamics
    def step(self, cmd, a_max=1.0, alpha_max=3.0):
        cmd = np.asarray(cmd, np.float32).copy()
        cmd[~self.omni, 1] = 0.0                     # differential drive: no lateral velocity
        dv = np.clip(cmd - self.vel, -np.array([a_max, a_max, alpha_max]) * DT,
                     np.array([a_max, a_max, alpha_max]) * DT)
        self.vel += dv
        c, s = np.cos(self.pose[:, 2]), np.sin(self.pose[:, 2])
        self.pose[:, 0] += (c * self.vel[:, 0] - s * self.vel[:, 1]) * DT
        self.pose[:, 1] += (s * self.vel[:, 0] + c * self.vel[:, 1]) * DT
        self.pose[:, 2] = (self.pose[:, 2] + self.vel[:, 2] * DT + np.pi) % (2 * np.pi) - np.pi
        prev = self.contact.copy()
        self.contact[:] = False
        self._resolve()
        self.onsets += int((self.contact & ~prev).sum())

    def _resolve(self):
        d = self.pose[:, None, :2] - self.pose[None, :, :2]
        r = np.linalg.norm(d, axis=-1) + np.eye(self.n) * 1e3
        hit = r < 2 * RADIUS
        if hit.any():
            self.collisions += int(hit.sum() // 2)
            self.contact |= hit.any(1)
            push = (np.where(hit, (2 * RADIUS - r) / 2, 0)[..., None] * d / r[..., None]).sum(1)
            self.pose[:, :2] += push
        # walls: distance from each centre to every segment
        p = self.pose[:, None, :2]
        a, b = self.segs[None, :, :2], self.segs[None, :, 2:]
        ab = b - a
        t = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9), 0, 1)
        q = a + t[..., None] * ab
        dist = np.linalg.norm(p - q, axis=-1)
        k = dist.argmin(1)
        dm = dist[np.arange(self.n), k]
        bad = dm < RADIUS
        if bad.any():
            self.collisions += int(bad.sum())
            self.contact |= bad
            v = p[bad, 0] - q[bad, k[bad]]
            self.pose[bad, :2] += v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6) * \
                (RADIUS - dm[bad])[:, None]

    # ------------------------------------------------------------------ sensing
    def _cast(self, origins, angles, max_range):
        """origins [n, 2], angles [n, m] (world) -> distance, colour, object height of the first hit [n, m]."""
        o = origins[:, None, None, :]
        dvec = np.stack([np.cos(angles), np.sin(angles)], -1)[:, :, None, :]       # [n, m, 1, 2]
        # cull segments whose bounding box is farther than max_range from the robot (long walls are kept)
        sx0, sx1 = np.minimum(self.segs[:, 0], self.segs[:, 2]), np.maximum(self.segs[:, 0], self.segs[:, 2])
        sy0, sy1 = np.minimum(self.segs[:, 1], self.segs[:, 3]), np.maximum(self.segs[:, 1], self.segs[:, 3])
        ox, oy = origins[:, None, 0], origins[:, None, 1]
        near = (np.maximum(np.maximum(sx0[None] - ox, ox - sx1[None]), 0) < max_range) & \
               (np.maximum(np.maximum(sy0[None] - oy, oy - sy1[None]), 0) < max_range)
        idx = np.where(near.any(0))[0]
        if len(idx) == 0:                                   # nothing within range (e.g. a robot left the map)
            idx = np.array([0])
            S = np.array([[1e6, 1e6, 1e6 + 1, 1e6]], np.float32)
        else:
            S = self.segs[idx]
        a, e = S[None, None, :, :2], (S[:, 2:] - S[:, :2])[None, None]
        ao = a - o
        den = dvec[..., 0] * e[..., 1] - dvec[..., 1] * e[..., 0]
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        t = (ao[..., 0] * e[..., 1] - ao[..., 1] * e[..., 0]) / den
        u = (ao[..., 0] * dvec[..., 1] - ao[..., 1] * dvec[..., 0]) / den
        t = np.where((t > 0) & (u >= 0) & (u <= 1), t, np.inf)
        k = t.argmin(-1)
        dist = np.take_along_axis(t, k[..., None], -1)[..., 0]
        col = self.seg_col[idx][np.minimum(k, len(idx) - 1)]
        hgt = self.seg_h[idx][np.minimum(k, len(idx) - 1)]
        # other robots (discs)
        c = self.pose[None, None, :, :2] - o                                         # [n, 1, n, 2]
        proj = (c * dvec).sum(-1)
        perp2 = (c * c).sum(-1) - proj ** 2
        tr = np.where((perp2 < RADIUS ** 2) & (proj > 0), proj - np.sqrt(np.maximum(RADIUS ** 2 - perp2, 0)), np.inf)
        tr[np.arange(self.n), :, np.arange(self.n)] = np.inf                       # not itself
        kr = tr.argmin(-1)
        dr = np.take_along_axis(tr, kr[..., None], -1)[..., 0]
        rob = dr < dist
        dist = np.where(rob, dr, dist)
        col = np.where(rob[..., None], PALETTE[kr % len(PALETTE)], col)
        hgt = np.where(rob, ROBOT_H, hgt)
        dist = np.minimum(dist, max_range)
        return dist, col, hgt

    def camera(self):
        rel = np.linspace(FOV / 2, -FOV / 2, CAM_W, dtype=np.float32)
        ang = self.pose[:, 2:3] + rel[None]
        dist, col, hgt = self._cast(self.pose[:, :2], ang, CAM_RANGE)
        dist = dist * np.cos(rel)[None]                                             # fish-eye correction
        f = (CAM_W / 2) / math.tan(FOV / 2)
        cam_z = 0.3
        rows = np.arange(CAM_H, dtype=np.float32)[None, :, None] - CAM_H / 2 + 0.5  # +down
        top = -(hgt - cam_z)[:, None, :] * f / np.maximum(dist, 0.05)[:, None, :]
        bot = cam_z * f / np.maximum(dist, 0.05)[:, None, :]
        inside = (rows >= top) & (rows <= bot) & (dist < CAM_RANGE)[:, None, :]
        shade = np.clip(1.2 - dist / CAM_RANGE, 0.25, 1.0)[:, None, :, None]
        img = np.where(rows[..., None] > 0, np.uint8(90), np.uint8(200)) * np.ones((1, 1, 1, 3), np.uint8)
        img = np.broadcast_to(img, (self.n, CAM_H, CAM_W, 3)).copy()
        obj = (col[:, None, :, :] * shade).astype(np.uint8)
        img = np.where(inside[..., None], np.broadcast_to(obj, img.shape), img)
        return img                                                                  # [n, 48, 64, 3] uint8

    def ring(self):
        ang = self.pose[:, 2:3] + np.linspace(0, 2 * np.pi, RING, endpoint=False, dtype=np.float32)[None]
        return self._cast(self.pose[:, :2], ang, RING_RANGE)[0]                    # [n, 16] metres
