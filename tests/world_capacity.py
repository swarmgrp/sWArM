"""How many robots (+3 deposits) fit in each SWARM world with 1.2 m spacing (random sequential placement)."""
import json
from pathlib import Path

import numpy as np

from swarm_sim.core import load_world
from tests.bench_sim import free_spots

WORLDS = ["empty_arena", "colored_warehouse", "rubber_factory", "pallet_warehouse", "tugbot_warehouse",
          "electrical_substation", "parking_lot", "supermarket"]
res = {}
for name in WORLDS:
    w = load_world(name)
    best = 0
    for n in (5, 6, 8, 10, 12):
        ok = sum(free_spots(w, n + 3, np.random.default_rng(s), tries=4000) is not None for s in range(3))
        if ok >= 2:
            best = n
        else:
            break
    x0, y0, x1, y1 = w["extent"]
    res[name] = dict(extent_m=[round(float(x1 - x0), 1), round(float(y1 - y0), 1)], segments=int(len(w["segs"])),
                     max_team_tested=best)
    print(name, res[name], flush=True)
(Path(__file__).resolve().parents[1] / "results" / "world_capacity.json").write_text(json.dumps(res, indent=1))
