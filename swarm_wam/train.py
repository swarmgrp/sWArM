"""Train sWArM (behaviour cloning) on state-only episodes; images rendered on the GPU.

  python -m swarm_wam.train --data data/expert [more data dirs ...] --out runs/bc_full --steps 20000
  ablations: --ablation full | no_msg | no_plan | camera_only | ring_only
  --dry-run   one forward/backward on one batch (no optimiser step, nothing saved): checks the pipeline only.
CPU use: --workers data-loader processes (default 2); rendering and the model run on the GPU.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from swarm_sim.episode import get_map
from swarm_sim.render_torch import WorldBank
from swarm_sim.worlds import WORLDS
from swarm_wam.data import Episodes, collate, render_inputs, sample
from swarm_wam.model import SwarmWAM, SwarmWAMConfig

ABLATIONS = {
    "full": dict(),
    "no_msg": dict(use_msg=False),
    "no_plan": dict(use_plan=False),
    "camera_only": dict(use_ring=False),
    "ring_only": dict(use_camera=False),
}


class _Idx:
    """Only the world-name -> index map travels to the loader workers (no CUDA tensors)."""

    def __init__(self, idx):
        self.idx = idx


class SampleSet(Dataset):
    def __init__(self, eps, index, train, use_plan=True, seed=0):
        self.eps, self.index, self.train, self.use_plan, self.seed = eps, index, train, use_plan, seed

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        e, t, i = self.index[k]
        rng = np.random.default_rng((self.seed, int(k), int(time.time_ns() % 1_000_000)) if self.train else (self.seed, int(k)))
        return sample(self.eps, int(e), int(t), int(i), rng, train=self.train, use_plan=self.use_plan)


class CurriculumSampler(Sampler):
    """Task-balanced sampling; during the first `warm` fraction of training only teams of N <= n_warm."""

    def __init__(self, eps, index, steps, bs, warm=0.15, n_warm=6, seed=0):
        self.steps, self.bs, self.warm, self.seed = steps, bs, warm, seed
        tasks = np.array([eps.eps[e][0]["spec"]["task"] for e in index[:, 0]])
        ns = np.array([eps.eps[e][0]["spec"]["n"] for e in index[:, 0]])
        _, inv, cnt = np.unique(tasks, return_inverse=True, return_counts=True)
        w = 1.0 / cnt[inv]
        self.w_all = w / w.sum()
        ww = np.where(ns <= n_warm, w, 0.0)
        self.w_warm = ww / ww.sum() if ww.sum() > 0 else self.w_all

    def __len__(self):
        return self.steps * self.bs

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        n_warm = int(self.warm * self.steps)
        for s in range(self.steps):
            w = self.w_warm if s < n_warm else self.w_all
            yield from rng.choice(len(w), self.bs, p=w).tolist()


def split(eps, val_frac=0.05):
    """Validation episodes by seed (deterministic), never mixed with training."""
    is_val = np.array([(m["spec"]["seed"] * 2654435761 % 1000) < val_frac * 1000 for m, _ in eps.eps])
    return is_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--ablation", default="full", choices=list(ABLATIONS))
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--n-range", type=int, nargs=2, default=[5, 10])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--max-eps", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prev-action", action="store_true", help="feed the previous command (off by default: the policy copies itself)")
    ap.add_argument("--no-twist", action="store_true", help="do not feed the measured twist")
    ap.add_argument("--twist-drop", type=float, default=0.5)
    ap.add_argument("--route", action="store_true", help="route hint input (needs <episode>.route.npy)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    abl = ABLATIONS[a.ablation]
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    eps = Episodes(a.data, n_range=tuple(a.n_range), max_eps=a.max_eps, route=a.route)
    if not eps.eps:
        raise SystemExit("no successful episodes found in " + " ".join(a.data))
    is_val = split(eps, a.val_frac)
    index = eps.index(stride=a.stride)
    tr_idx = index[~is_val[index[:, 0]]]
    va_idx = index[is_val[index[:, 0]]]
    print(f"episodes {len(eps.eps)} (val {is_val.sum()}), samples train {len(tr_idx)} val {len(va_idx)}", flush=True)
    bank = WorldBank({w: get_map(w) for w in WORLDS}, dev)
    cfg = SwarmWAMConfig(**{k: v for k, v in abl.items() if k in ("use_msg",)},
                         use_prev_action=a.prev_action, use_twist=not a.no_twist, twist_drop=a.twist_drop)
    if a.init:                                       # fine-tuning keeps the architecture/input flags
        ck = torch.load(a.init, map_location=dev)
        cfg = SwarmWAMConfig(**ck["cfg"])
        cfg.use_route = cfg.use_route or a.route
    else:
        cfg.use_route = a.route
    model = SwarmWAM(cfg).to(dev)
    if a.init:
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        assert not unexpected and all(k.startswith("route.") for k in missing), (missing, unexpected)
    use_plan = abl.get("use_plan", True)
    rcam, rring = abl.get("use_camera", True), abl.get("use_ring", True)
    ds = SampleSet(eps, tr_idx, True, use_plan, a.seed)
    steps = 4 if a.dry_run else a.steps
    dl = DataLoader(ds, batch_size=a.bs, sampler=CurriculumSampler(eps, tr_idx, steps, a.bs, seed=a.seed),
                    num_workers=0 if a.dry_run else a.workers, collate_fn=lambda it, _w=_Idx(dict(bank.idx)): collate(it, _w),
                    persistent_workers=False, prefetch_factor=None if a.dry_run or a.workers == 0 else 2)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s / max(a.steps, 1), 1.0))))
    out = Path(a.out)
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(dict(args=vars(a), model=cfg.to_dict()), indent=1))
    log = None if a.dry_run else open(out / "log.jsonl", "a")
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev.type == "cuda" else dict(device_type="cpu", enabled=False)
    t0 = time.time()
    model.train()
    for step, b in enumerate(dl):
        b = render_inputs(b, bank, dev, rcam, rring)
        with torch.autocast(**amp):
            loss, parts = model.loss(b)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if a.dry_run:                                            # forward/backward only: no optimiser step, no save
            if step == 0:
                dead = [n for n, p in model.named_parameters() if p.grad is None]
                print("dry-run OK: loss %.4f" % loss.item(), parts, "grad-norm %.3f" % gn.item(),
                      "params without grad:", dead, "image", tuple(b["image"].shape), flush=True)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.time()
            model.zero_grad(set_to_none=True)
            if step == steps - 1:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                print("dry-run timing: %.3f s per batch of %d (load + render + fwd/bwd), peak GPU %.2f GB" %
                      ((time.time() - t1) / (steps - 1), a.bs,
                       torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0), flush=True)
                return
            continue
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        if step % 50 == 0:
            rec = dict(step=step, loss=round(loss.item(), 4), lr=sched.get_last_lr()[0], gn=round(gn.item(), 3),
                       s_per_step=round((time.time() - t0) / (step + 1), 3), **{k: round(v, 4) for k, v in parts.items()})
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if (step + 1) % a.save_every == 0 or step + 1 == a.steps:
            torch.save(dict(model=model.state_dict(), cfg=cfg.to_dict(), step=step + 1), out / "last.pt")
        if (step + 1) % a.eval_every == 0 and len(va_idx):
            from swarm_wam.eval_offline import offline_eval
            res = offline_eval(model, eps, va_idx, bank, dev, n=2048, use_plan=use_plan, use_camera=rcam, use_ring=rring)
            res["step"] = step + 1
            print("VAL", json.dumps(res), flush=True)
            log.write(json.dumps(dict(val=res)) + "\n"); log.flush()
            model.train()


if __name__ == "__main__":
    main()
