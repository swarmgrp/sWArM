"""World geometry for sWArM-Sim: occupancy grid, free-space sampling, deposits, geodesic distance fields.

The polygons come from swarm_sim/maps/<world>_vector.yaml (vector maps of the SWARM Gazebo worlds) (outer ring + holes; a hole is free
space inside an obstacle outline). A point is blocked if it is inside an outer ring and not inside one of its
holes. Grids are cached per world under
~/.cache/swarm_sim (derived, a few hundred kB).
"""
import json
import os
from pathlib import Path

import numpy as np

from .core import RADIUS, load_world

WORLDS = ("tugbot_warehouse", "electrical_substation", "rubber_factory", "parking_lot", "supermarket",
          "pallet_warehouse", "colored_warehouse", "empty_arena")
SMALL_WORLDS = {"empty_arena": 6}                 # max team size for worlds that cannot host 10 (results/world_capacity.json)
RES = 0.2                                         # grid resolution (m)
DEPOSITS = (("green", (40, 170, 60)), ("blue", (40, 90, 220)), ("orange", (240, 140, 30)))
DEP_HALF = 0.25                                   # deposits are 0.5 m boxes (obstacles, rendered low)
CACHE = Path(os.environ.get("SWARM_CACHE", Path.home() / ".cache" / "swarm_sim"))


def _rings(name):
    import yaml
    from .core import load_world as _lw  # noqa: F401  (same map dir resolution)
    maps = Path(os.environ.get("SWARM_MAPS") or Path(__file__).resolve().parent / "maps")
    w = yaml.safe_load((maps / f"{name}_vector.yaml").read_text())
    return w, [(np.asarray(o["outer"], np.float64), [np.asarray(h, np.float64) for h in (o.get("holes") or [])])
               for o in w["obstacles"]]


def _inside(pts, poly):
    """Even-odd ray crossing, vectorised over points [M, 2]."""
    x, y = pts[:, 0:1], pts[:, 1:2]
    a, b = poly, np.roll(poly, -1, 0)
    cond = (a[None, :, 1] > y) != (b[None, :, 1] > y)
    xs = a[None, :, 0] + (y - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / np.where(
        b[None, :, 1] == a[None, :, 1], 1e-12, b[None, :, 1] - a[None, :, 1])
    return ((cond & (x < xs)).sum(1) % 2) == 1


class Map:
    """Occupancy, clearance and the largest connected free region of one world."""

    def __init__(self, name):
        self.name = name
        self.world = load_world(name)
        x0, y0, x1, y1 = self.world["extent"]
        self.origin = np.array([x0, y0], np.float64)
        self.shape = (int(np.ceil((y1 - y0) / RES)), int(np.ceil((x1 - x0) / RES)))   # rows (y), cols (x)
        f = CACHE / f"{name}_{RES}.npz"
        if f.exists():
            self.occ = np.load(f)["occ"]
        else:
            self.occ = self._rasterize()
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, occ=self.occ)
        self._finish()

    def _rasterize(self):
        _, rings = _rings(self.name)
        H, W = self.shape
        yy, xx = np.mgrid[0:H, 0:W]
        pts = np.stack([self.origin[0] + (xx.ravel() + 0.5) * RES, self.origin[1] + (yy.ravel() + 0.5) * RES], 1)
        occ = np.zeros(len(pts), bool)
        for outer, holes in rings:
            lo, hi = outer.min(0) - RES, outer.max(0) + RES
            m = np.all((pts >= lo) & (pts <= hi), 1)
            if not m.any():
                continue
            ins = _inside(pts[m], outer)
            for h in holes:
                ins &= ~_inside(pts[m], h)
            occ[np.where(m)[0][ins]] = True
        occ = occ.reshape(H, W)
        # thin walls (single segments narrower than a cell) are caught by marking cells crossed by any edge
        for s in self.world["segs"]:
            n = int(np.ceil(np.hypot(s[2] - s[0], s[3] - s[1]) / (RES / 2))) + 1
            t = np.linspace(0, 1, n)
            c = self.cell(np.stack([s[0] + t * (s[2] - s[0]), s[1] + t * (s[3] - s[1])], 1))
            ok = (c[:, 0] >= 0) & (c[:, 0] < H) & (c[:, 1] >= 0) & (c[:, 1] < W)
            occ[c[ok, 0], c[ok, 1]] = True
        occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
        return occ

    def _finish(self, extra_occ=None):
        from scipy import ndimage
        occ = self.occ if extra_occ is None else (self.occ | extra_occ)
        self.clear = ndimage.distance_transform_edt(~occ) * RES                    # metres to nearest obstacle
        free = self.clear > RADIUS + 0.12
        lab, n = ndimage.label(free)
        if n:
            big = np.argmax(np.bincount(lab.ravel())[1:]) + 1
            free = lab == big
        self.free = free
        self.occ_now = occ

    # ------------------------------------------------------------------ helpers
    def cell(self, xy):
        xy = np.atleast_2d(xy)
        return np.stack([((xy[:, 1] - self.origin[1]) / RES).astype(int), ((xy[:, 0] - self.origin[0]) / RES).astype(int)], 1)

    def xy(self, rc):
        rc = np.atleast_2d(rc)
        return np.stack([self.origin[0] + (rc[:, 1] + 0.5) * RES, self.origin[1] + (rc[:, 0] + 0.5) * RES], 1)

    def clearance(self, xy):
        c = self.cell(xy)
        H, W = self.shape
        ok = (c[:, 0] >= 0) & (c[:, 0] < H) & (c[:, 1] >= 0) & (c[:, 1] < W)
        out = np.zeros(len(c))
        out[ok] = self.clear[c[ok, 0], c[ok, 1]]
        return out

    def is_free(self, xy, clearance=RADIUS + 0.12):
        c = self.cell(xy)
        H, W = self.shape
        ok = (c[:, 0] >= 0) & (c[:, 0] < H) & (c[:, 1] >= 0) & (c[:, 1] < W)
        res = np.zeros(len(c), bool)
        res[ok] = self.free[c[ok, 0], c[ok, 1]] & (self.clear[c[ok, 0], c[ok, 1]] >= clearance)
        return res

    def sample(self, n, rng, min_sep=1.2, clearance=0.5, avoid=(), avoid_sep=1.5, near=None, near_r=None, tries=20000):
        """n free points (largest free component) with pairwise separation; None if impossible."""
        cand = np.argwhere(self.free & (self.clear >= clearance))
        if near is not None:
            p = self.xy(cand)
            cand = cand[np.linalg.norm(p - np.asarray(near), axis=1) <= near_r]
        if len(cand) == 0:
            return None
        pts = []
        avoid = [np.asarray(a) for a in avoid]
        for _ in range(tries):
            p = self.xy(cand[rng.integers(len(cand))])[0] + rng.uniform(-RES / 2, RES / 2, 2)
            if any(np.linalg.norm(p - q) < min_sep for q in pts) or any(np.linalg.norm(p - q) < avoid_sep for q in avoid):
                continue
            pts.append(p)
            if len(pts) == n:
                return np.array(pts)
        return None

    def with_deposits(self, deposits):
        """Copy of the map with the deposit boxes added as obstacles (for planning and clearance)."""
        m = object.__new__(Map)
        m.__dict__.update({k: v for k, v in self.__dict__.items()})
        m._g = None
        extra = np.zeros_like(self.occ)
        for x, y, h, _ in deposits:
            lo, hi = self.cell([[x - h, y - h]])[0], self.cell([[x + h, y + h]])[0]
            extra[max(lo[0], 0):hi[0] + 1, max(lo[1], 0):hi[1] + 1] = True
        m._finish(extra)
        return m

    def _graph(self):
        """CSR graph of the 8-connected free grid (built once per map, C Dijkstra afterwards)."""
        if getattr(self, "_g", None) is not None:
            return self._g
        from scipy.sparse import csr_matrix
        H, W = self.shape
        idx = -np.ones((H, W), np.int64)
        cells = np.argwhere(self.free)
        idx[cells[:, 0], cells[:, 1]] = np.arange(len(cells))
        rows, cols, wts = [], [], []
        for dr, dc, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142), (1, -1, 1.4142)):
            r2, c2 = cells[:, 0] + dr, cells[:, 1] + dc
            ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
            ok[ok] &= idx[r2[ok], c2[ok]] >= 0
            a, b = idx[cells[ok, 0], cells[ok, 1]], idx[r2[ok], c2[ok]]
            rows += [a, b]; cols += [b, a]; wts += [np.full(len(a), w * RES)] * 2
        n = len(cells)
        self._g = (csr_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)),
                   idx, cells)
        return self._g

    def distance_field(self, goal):
        """Geodesic distance (m) from every free cell to `goal` (inf elsewhere)."""
        from scipy.sparse.csgraph import dijkstra
        G, idx, cells = self._graph()
        g = self.cell(goal)[0]
        H, W = self.shape
        if not (0 <= g[0] < H and 0 <= g[1] < W) or idx[g[0], g[1]] < 0:
            g = cells[np.argmin(np.abs(cells - g).sum(1))]                       # snap to nearest free cell
        d = dijkstra(G, indices=int(idx[g[0], g[1]]))
        D = np.full((H, W), np.inf)
        D[cells[:, 0], cells[:, 1]] = d
        return D


def place_deposits(m, rng):
    """Three deposits in open space (preferably clearance >= 2 m so a ring of 10 fits and 5 m apart)."""
    for sep in (5.0, 3.5, 2.5):
        for clr in (2.0, 1.6, 1.2, 0.9):
            p = m.sample(3, rng, min_sep=sep, clearance=clr, tries=3000)
            if p is not None:
                return [(float(x), float(y), DEP_HALF, col) for (x, y), (_, col) in zip(p, DEPOSITS)]
    raise RuntimeError(f"cannot place deposits in {m.name}")
