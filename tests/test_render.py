"""The PyTorch renderer must reproduce the NumPy renderer (camera pixels and ring ranges) on real scenes."""
import numpy as np
import torch

from swarm_sim.core import DT
from swarm_sim.episode import Episode, get_map, make_spec
from swarm_sim.render_torch import WorldBank, camera, ring
from swarm_sim.worlds import WORLDS


def main():
    maps = {w: get_map(w) for w in WORLDS}
    bank = WorldBank(maps, "cpu")
    worst_pix, worst_ring = 0.0, 0.0
    for seed in (11, 12, 13, 14):
        spec = make_spec(seed, n=8 if seed % 2 else 6)
        ep = Episode(spec, record=False)
        for _ in range(60):                                  # let the team move a little
            cmd, _ = ep.expert.command(ep.sim.pose.copy(), ep.sim.vel.copy(), DT)
            ep.stage.update(ep.sim.pose)
            ep.sim.step(cmd)
        n = ep.n
        ref = ep.sim.camera().astype(np.float32) / 255.0      # [n, 48, 64, 3]
        ref_r = ep.sim.ring()
        dep = np.array([[d[0], d[1], d[2], k] for k, d in enumerate(spec["deposits"])], np.float32)
        sc = bank.scene([bank.idx[spec["world"]]] * n, np.repeat(dep[None], n, 0),
                        np.repeat(ep.sim.pose[None], n, 0), np.ones((n, n), bool), np.arange(n))
        pose = torch.from_numpy(ep.sim.pose.copy())
        img = camera(sc, pose).permute(0, 2, 3, 1).numpy()
        rg = ring(sc, pose).numpy()
        diff = np.abs(img - ref).max(-1) > 1.5 / 255
        worst_pix = max(worst_pix, diff.mean())
        worst_ring = max(worst_ring, np.abs(rg - ref_r).max())
        print(spec["world"], n, "pixels differing: %.4f%%" % (100 * diff.mean()), "ring max |d| %.2e m" % np.abs(rg - ref_r).max())
    assert worst_pix < 0.002 and worst_ring < 1e-3, (worst_pix, worst_ring)
    print("OK")


if __name__ == "__main__":
    main()
