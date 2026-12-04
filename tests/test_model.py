"""CPU checks of the sWArM model: shapes, gradients, neighbour-permutation invariance, cost for a team of 10.
    OMP_NUM_THREADS=1 nice -n 19 python -m tests.test_model
"""
import json
import time
from pathlib import Path

import torch

from swarm_wam.model import SwarmWAM, SwarmWAMConfig, random_batch


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cfg = SwarmWAMConfig()
    m = SwarmWAM(cfg)
    n_par = sum(p.numel() for p in m.parameters())
    n_cnn = sum(p.numel() for p in m.cnn.parameters())
    print("params %.2f M (camera CNN %.2f M)" % (n_par / 1e6, n_cnn / 1e6))
    b = random_batch(cfg, 16)
    loss, parts = m.loss(b)
    loss.backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None]
    print("loss %.3f" % loss.item(), parts, "no grad:", dead)
    assert torch.isfinite(loss) and not dead
    m.eval()
    # neighbour slots are a set: permuting them must not change the ego's outputs
    b1 = random_batch(cfg, 2)
    b1["nb_present"][:] = True
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    b2 = {k: v for k, v in b1.items()}
    for k in ("nb_plan", "nb_phase", "nb_age", "nb_rel", "nb_present"):
        b2[k] = b1[k][:, perm]
    a = torch.randn(2, cfg.chunk, 3); f = torch.randn(2, 1 + cfg.k_neighbors, 3, 2)
    f2 = torch.cat([f[:, :1], f[:, 1:][:, perm]], 1)
    t1 = torch.full((2,), 0.5)
    with torch.no_grad():
        o1, o2 = m(b1, a, t1, f, t1), m(b2, a, t1, f2, t1)
    d = (o1["risk"] - o2["risk"]).abs().max().item()
    print("neighbour permutation |d risk| = %.1e" % d)
    assert d < 1e-5
    # cost of one control step for a team of 10 (batched), 5 Euler steps, one CPU thread
    b10 = random_batch(cfg, 10)
    m.act(b10)
    t = time.perf_counter()
    for _ in range(5):
        m.act(b10, steps=5)
    ms = (time.perf_counter() - t) / 5 * 1e3
    print("team of 10, 5 Euler steps, 1 CPU thread: %.0f ms per control step" % ms)
    out = Path(__file__).resolve().parents[1] / "results" / "model_check.json"
    out.write_text(json.dumps(dict(params_M=round(n_par / 1e6, 2), cnn_M=round(n_cnn / 1e6, 2),
                                   permutation_diff=d, cpu_ms_team10_5steps=round(ms, 1)), indent=1))
    print("OK")


if __name__ == "__main__":
    main()
