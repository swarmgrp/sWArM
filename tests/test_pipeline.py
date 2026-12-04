"""End-to-end plumbing test with an UNTRAINED (random) model. Nothing here trains:
  1. 6 expert episodes into a temporary directory (state-only npz);
  2. train.py --dry-run: one forward/backward on one batch, no optimiser step, nothing saved;
  3. offline criteria (C1/C2 code path) with a random checkpoint;
  4. one closed-loop episode with the policy, one with stall-gated selection, one episode under the mux;
  5. paired statistics code path.
    python -m tests.test_pipeline [--device cuda]
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="swarm_smoke_"))
    py = sys.executable
    t = time.time()
    subprocess.run([py, "-m", "swarm_sim.gen_data", "--out", str(tmp / "expert"), "--seeds", "1000000", "1000006"], check=True)
    files = sorted((tmp / "expert").glob("*.npz"))
    print(f"[1] {len(files)} expert episodes, {sum(f.stat().st_size for f in files) / 1e6:.2f} MB, {time.time() - t:.0f} s")
    from swarm_sim.episode import load
    meta, arr = load(files[0])
    print("    arrays:", {k: (v.shape, str(v.dtype)) for k, v in arr.items()})
    subprocess.run([py, "-m", "swarm_wam.train", "--data", str(tmp / "expert"), "--out", str(tmp / "dry"), "--dry-run",
                    "--bs", "32", "--device", a.device], check=True)
    print("[2] dry-run done")
    from swarm_sim.episode import get_map
    from swarm_sim.render_torch import WorldBank
    from swarm_sim.worlds import WORLDS
    from swarm_wam.data import Episodes
    from swarm_wam.eval_offline import offline_eval
    from swarm_wam.model import SwarmWAM, SwarmWAMConfig
    torch.manual_seed(0)
    cfg = SwarmWAMConfig()
    model = SwarmWAM(cfg).to(a.device)
    ck = tmp / "random.pt"
    torch.save(dict(model=model.state_dict(), cfg=cfg.to_dict(), step=0), ck)
    eps = Episodes([str(tmp / "expert")])
    idx = eps.index(stride=8)
    bank = WorldBank({w: get_map(w) for w in WORLDS}, a.device)
    res = offline_eval(model, eps, idx, bank, torch.device(a.device), n=256, bs=64)
    print("[3] offline (random model):", {k: round(v, 3) for k, v in res.items() if k.startswith(("C1_gain_event", "C2_auroc", "stall"))})
    for args in ([], ["--select", "model", "--tau", "0.0"]):
        out = tmp / f"eval{'_sel' if args else ''}.jsonl"
        t = time.time()
        subprocess.run([py, "-m", "swarm_wam.evaluate", "--ckpt", str(ck), "--set", "smoke", "--shards", "6",
                        "--out", str(out), "--device", a.device] + args, check=True, stdout=subprocess.DEVNULL)
        r = json.loads(open(out).readline())
        print(f"[4] closed loop {'(gated selection)' if args else ''}: success {r['success']} progress {r['progress']:.2f} "
              f"sim {r['sim_s']} s wall {time.time() - t:.0f} s selections {r.get('n_select')}")
    t = time.time()
    subprocess.run([py, "-m", "swarm_sim.gen_data", "--out", str(tmp / "dag"), "--seeds", "2000000", "2000001",
                    "--policy", str(ck), "--device", a.device], check=True)
    meta, arr = load(next((tmp / "dag").glob("*.npz")))
    pol = arr["policy"].mean()
    diff = np.abs(arr["cmd_exec"].astype(float) - arr["cmd_expert"].astype(float)).max(-1)[arr["policy"]].mean() if pol else 0
    print(f"[4] DAgger episode: policy-driven fraction {pol:.2f}, mean |exec - expert| on policy ticks {diff:.3f}, wall {time.time() - t:.0f} s")
    subprocess.run([py, "-m", "swarm_wam.evaluate", "--compare", str(tmp / "eval.jsonl"), str(tmp / "eval_sel.jsonl")], check=True)
    print("[5] OK  (temporary files in", tmp, ")")


if __name__ == "__main__":
    main()
