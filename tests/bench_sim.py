"""Cost of the prototype simulator: steps/s with camera + ring for N = 5 and 10 robots on one CPU core.
    OMP_NUM_THREADS=1 nice -n 19 python -m tests.bench_sim
Writes results/bench_sim.json and results/camera_examples.png (first robot's 64x48 view per world).
"""
import json
import time
from pathlib import Path

import numpy as np

from swarm_sim.core import World, load_world, RADIUS

WORLDS = ["empty_arena", "colored_warehouse", "rubber_factory", "pallet_warehouse"]
OUT = Path(__file__).resolve().parents[1] / "results"


def free_spots(world, n, rng, margin=0.5, tries=20000):
    x0, y0, x1, y1 = world["extent"]
    pts = []
    tmp = World(world, 1, ["diff"], [])
    while len(pts) < n:
        tries -= 1
        if tries < 0:
            return None
        p = rng.uniform([x0 + 1, y0 + 1], [x1 - 1, y1 - 1])
        if any(np.hypot(*(p - q)) < 4 * RADIUS + margin for q in pts):
            continue
        tmp.pose[0, :2] = p
        tmp.collisions = 0
        before = tmp.pose[0, :2].copy()
        tmp._resolve()
        if tmp.collisions == 0 and np.allclose(before, tmp.pose[0, :2]):
            pts.append(p)
    return np.array(pts, np.float32)


def main():
    res, views = {}, []
    rng = np.random.default_rng(0)
    for name in WORLDS:
        w = load_world(name)
        for n in (5, 10):
            spots = free_spots(w, n + 3, rng)
            if spots is None:
                res[f"{name}_n{n}"] = dict(fits=False)
                print(name, n, "does not fit (n + 3 discs with 1.2 m spacing)", flush=True)
                continue
            deps = [(spots[n + i, 0], spots[n + i, 1], 0.4, c) for i, c in
                    enumerate([(40, 170, 60), (40, 90, 220), (240, 140, 30)])]
            sim = World(w, n, ["diff", "omni"] * (n // 2) + ["diff"] * (n % 2), deps, seed=1)
            sim.pose[:, :2] = spots[:n]
            sim.pose[:, 2] = rng.uniform(-np.pi, np.pi, n)
            cmd = np.tile([0.3, 0.0, 0.2], (n, 1)).astype(np.float32)
            for _ in range(5):
                sim.step(cmd); sim.camera(); sim.ring()
            T = 60
            t0 = time.perf_counter()
            for _ in range(T):
                sim.step(cmd)
            t1 = time.perf_counter()
            for _ in range(T):
                img = sim.camera()
            t2 = time.perf_counter()
            for _ in range(T):
                sim.ring()
            t3 = time.perf_counter()
            step_ms, cam_ms, ring_ms = [(b - a) / T * 1e3 for a, b in ((t0, t1), (t1, t2), (t2, t3))]
            tot = step_ms + cam_ms + ring_ms
            res[f"{name}_n{n}"] = dict(segments=int(len(w["segs"])), step_ms=round(step_ms, 2),
                                       camera_ms=round(cam_ms, 2), ring_ms=round(ring_ms, 2),
                                       total_ms=round(tot, 2), realtime_factor_15hz=round((1000 / 15) / tot, 1))
            print(name, n, res[f"{name}_n{n}"], flush=True)
            if n == 10:
                views.append(img[:4])
    OUT.mkdir(exist_ok=True)
    (OUT / "bench_sim.json").write_text(json.dumps(res, indent=1))
    try:
        from PIL import Image
        grid = np.concatenate([np.concatenate(list(v), 1) for v in views], 0)      # worlds x 4 robots
        Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save(
            OUT / "camera_examples.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
