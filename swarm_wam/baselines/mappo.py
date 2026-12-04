"""Graph MAPPO baseline (shared GNN actor + centralized critic, PPO), trained by interaction with sWArM-Sim.

The reference (Omotuyi & Kumar, RAS 2026) is not open-access; this is the standard graph-MAPPO recipe (MAPPO, Yu et
al. 2022, with a GNN actor as in InforMARL / graph-RL controllers):
  actor   a decentralized graph actor (graph_actor.GNNActor, d = 256, 3 hops, ~2.6 M parameters) on
          the same per-robot inputs (2 camera frames, ring, anchor, route hint, instruction) over the radio graph
          (K <= 6 within 5 m); Gaussian over the normalized body twist, held for R = 4 ticks (0.27 s);
  critic  centralized (training only): a small transformer over every robot's privileged state relative to the
          evaluated robot (positions, expert targets, velocities), the task and the elapsed time;
  PPO     GAE(0.99, 0.95), clip 0.2, 4 epochs, Adam 3e-4, entropy 1e-3, advantage normalization, bootstrapping on
          time-limit truncation; rewards in rl_env.py;
  budget  14.1 M team simulator ticks = the size of sWArM's records, 4 CPU workers.
Deployment: the actor's mean, decided every R ticks; the hop messages use the same tick's features (synchronous,
as in training) with the senders' positions from the previous tick.

  python -m swarm_wam.baselines.mappo --out runs/baselines/mappo
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from swarm_wam.baselines.graph_actor import GNNActor, graph_edges
from swarm_wam.data import SCALE

R_DEC = 4
TASKS = ("formation", "gather", "follow", "swap", "patrol", "sequence")


# ------------------------------------------------------------------------------------------------ env builder
class Builder:
    needs_camera = True

    def reset(self, env):
        from swarm_sim.tasks import encode, vocabulary
        from swarm_wam.route import RouteHints
        env.route = RouteHints(env.ep.m)
        env.vocab_idx = {w: i for i, w in enumerate(vocabulary())}
        env.encode = encode
        env.prev_pose = env.ep.sim.pose.copy()
        return None

    def on_stage(self, env):
        pass

    def obs(self, env):
        from swarm_wam.route import stage_goals
        ep = env.ep
        pose = ep.sim.pose.copy()
        image = np.concatenate([env.frames[-1], env.frames[-3]], -1).transpose(0, 3, 1, 2)            # uint8
        an = ep.stage.anchor(pose); an[:, :2] /= 5.0
        words = np.array([env.encode(ep.instructions[k], env.vocab_idx) for k in ep.instr_idx], np.int64)
        src, dst, rel = graph_edges(env.prev_pose, pose)
        tg = ep.stage.targets(pose)
        return dict(image=image, ring=(ep.sim.ring() / 6.0).astype(np.float32), anchor=an.astype(np.float32),
                    route=env.route(stage_goals(ep.stage), pose).astype(np.float32), words=words,
                    src=src, dst=dst, rel=rel, pose=pose.astype(np.float32), vel=ep.sim.vel.copy(),
                    tg=np.asarray(tg, np.float32), task=TASKS.index(ep.stage.t), tfrac=np.float32(env.tick / env.T))

    def command(self, env, act):
        env.prev_pose = env.ep.sim.pose.copy()
        return (np.clip(act, -1, 1) * SCALE).astype(np.float32)


# ------------------------------------------------------------------------------------------------ networks
class Critic(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.inp = nn.Linear(9, d)
        self.task = nn.Embedding(len(TASKS), d)
        self.t = nn.Linear(1, d)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    @staticmethod
    def features(pose, vel, tg):
        """[n, n, 9]: every robot k seen from robot i (ego frame of i)."""
        n = len(pose)
        c, s = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
        def ego(xy):                                               # xy [n(k), 2] world -> [n(i), n(k), 2]
            d = xy[None] - pose[:, None, :2]
            return torch.stack([c[:, None] * d[..., 0] + s[:, None] * d[..., 1], -s[:, None] * d[..., 0] + c[:, None] * d[..., 1]], -1)
        cw, sw = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
        vw = torch.stack([cw * vel[:, 0] - sw * vel[:, 1], sw * vel[:, 0] + cw * vel[:, 1]], -1)
        vrel = torch.stack([c[:, None] * vw[None, :, 0] + s[:, None] * vw[None, :, 1],
                            -s[:, None] * vw[None, :, 0] + c[:, None] * vw[None, :, 1]], -1)
        eye = torch.eye(n, device=pose.device)[..., None]
        return torch.cat([ego(pose[:, :2]) / 10, ego(tg) / 10, vrel / 0.5, vel[None, :, 2:3].expand(n, n, 1) / 1.5,
                          eye, torch.ones_like(eye)], -1)

    def forward(self, teams):
        """teams: list of (pose, vel, tg, task, tfrac) tensors -> values for every robot, concatenated."""
        outs = []
        for pose, vel, tg, task, tf in teams:
            f = self.features(pose, vel, tg)
            x = self.inp(f) + self.task.weight[task] + self.t(tf.view(1, 1))
            n = len(pose)
            h = self.enc(x)
            outs.append(self.out(h[torch.arange(n), torch.arange(n)])[:, 0])
        return torch.cat(outs)


class Agent(nn.Module):
    def __init__(self, d=256, hops=3):
        super().__init__()
        self.actor = GNNActor(d, hops, 3)
        self.log_std = nn.Parameter(torch.full((3,), -0.7))
        self.critic = Critic()


def batch_obs(obs_list, device):
    """Concatenate team observations into one graph batch (robots stacked, edge indices offset)."""
    off = 0
    keys = ("image", "ring", "anchor", "route", "words")
    b = {k: [] for k in keys + ("src", "dst", "rel")}
    for o in obs_list:
        for k in keys:
            b[k].append(o[k])
        b["src"].append(o["src"] + off); b["dst"].append(o["dst"] + off); b["rel"].append(o["rel"])
        off += len(o["ring"])
    out = {k: torch.from_numpy(np.concatenate(v)).to(device, non_blocking=True) for k, v in b.items()}
    out["image"] = out["image"].float() / 255.0
    return out


def teams_of(obs_list, device):
    T = lambda x: torch.as_tensor(np.asarray(x), device=device)
    return [(T(o["pose"]).float(), T(o["vel"]).float(), T(o["tg"]).float(), int(o["task"]), T(o["tfrac"]).float())
            for o in obs_list]


# ------------------------------------------------------------------------------------------------ deployment
class MAPPOPolicy:
    def __init__(self, actor, device="cpu"):
        self.actor, self.device = actor.eval(), device

    @classmethod
    def load(cls, ckpt, device="cpu"):
        ck = torch.load(ckpt, map_location=device)
        ag = Agent(**ck["cfg"]).to(device)
        ag.load_state_dict(ck["model"])
        return cls(ag.actor, device)

    def reset(self, ep):
        from swarm_sim.tasks import encode, vocabulary
        from swarm_wam.route import RouteHints
        self.route = RouteHints(ep.m)
        self.vocab_idx = {w: i for i, w in enumerate(vocabulary())}
        self.encode = encode
        self.frames = []
        self.prev_pose = ep.sim.pose.copy()
        self.cmd = np.zeros((ep.n, 3), np.float32)

    @torch.no_grad()
    def command(self, ep, tick):
        from swarm_wam.route import stage_goals
        self.frames.append(ep.sim.camera()); self.frames = self.frames[-3:]
        if tick % R_DEC == 0:
            pose = ep.sim.pose.copy()
            img_p = self.frames[-3] if len(self.frames) >= 3 else self.frames[0]
            an = ep.stage.anchor(pose); an[:, :2] /= 5.0
            words = np.array([self.encode(ep.instructions[k], self.vocab_idx) for k in ep.instr_idx], np.int64)
            src, dst, rel = graph_edges(self.prev_pose, pose)
            o = dict(image=np.concatenate([self.frames[-1], img_p], -1).transpose(0, 3, 1, 2), ring=(ep.sim.ring() / 6.0).astype(np.float32),
                     anchor=an.astype(np.float32), route=self.route(stage_goals(ep.stage), pose).astype(np.float32),
                     words=words, src=src, dst=dst, rel=rel)
            mu, _ = self.actor(batch_obs([o], self.device))
            self.cmd = (mu.float().clamp(-1, 1).cpu().numpy() * SCALE).astype(np.float32)
        self.prev_pose = ep.sim.pose.copy()
        return self.cmd


# ------------------------------------------------------------------------------------------------ training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=14_119_182, help="team simulator ticks (sWArM's records)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--envs", type=int, default=2, help="envs per worker")
    ap.add_argument("--horizon", type=int, default=64, help="decisions per env per rollout")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=64, help="team-decisions per minibatch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from swarm_wam.baselines.rl_env import VecEnv
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    agent = Agent().to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    start_ticks, upd = 0, 0
    if (out / "last.pt").exists():                                     # resume
        ck = torch.load(out / "last.pt", map_location=dev)
        agent.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start_ticks, upd = ck["ticks"], ck["update"]
    (out / "config.json").write_text(json.dumps(dict(args=vars(a)), indent=1))
    log = open(out / "log.jsonl", "a")
    venv = VecEnv(a.workers, a.envs, R_DEC, "swarm_wam.baselines.mappo.Builder")
    NE = a.workers * a.envs
    obs = venv.obs
    ticks = start_ticks
    t0 = time.time()
    ep_stats = []
    while ticks < a.budget:
        buf = [[] for _ in range(NE)]                                  # per env: list of step records
        agent.eval()
        for h in range(a.horizon):
            with torch.no_grad():
                b = batch_obs(obs, dev)
                mu, _ = agent.actor(b)
                mu = mu.float()
                std = agent.log_std.exp()
                act = mu + std * torch.randn_like(mu)
                logp = (-0.5 * ((act - mu) / std) ** 2 - agent.log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
                val = agent.critic(teams_of(obs, dev))
            act_np, logp_np, val_np = act.cpu().numpy(), logp.cpu().numpy(), val.cpu().numpy()
            sizes = [len(o["ring"]) for o in obs]
            offs = np.cumsum([0] + sizes)
            res = venv.step([act_np[offs[e]:offs[e + 1]] for e in range(NE)])
            new_obs = []
            for e, (ob, rew, done, info) in enumerate(res):
                rec = dict(obs=obs[e], act=act_np[offs[e]:offs[e + 1]], logp=logp_np[offs[e]:offs[e + 1]],
                           val=val_np[offs[e]:offs[e + 1]], rew=rew, done=done, boot=None)
                if done:
                    if info["timeout"] and info.get("final_value_obs") is not None:
                        with torch.no_grad():
                            rec["boot"] = agent.critic(teams_of([info["final_value_obs"]], dev)).cpu().numpy()
                    ep_stats.append(dict(success=info["success"], n=info["n"], task=info["task"]))
                ticks += info["dt"]
                buf[e].append(rec)
                new_obs.append(ob)
            obs = new_obs
        # bootstrap values for the last obs
        with torch.no_grad():
            last_v = agent.critic(teams_of(obs, dev)).cpu().numpy()
        sizes = [len(o["ring"]) for o in obs]; offs = np.cumsum([0] + sizes)
        items = []
        for e in range(NE):
            nv = last_v[offs[e]:offs[e + 1]]
            adv = None
            for rec in reversed(buf[e]):
                if rec["done"]:
                    nv = rec["boot"] if rec["boot"] is not None else np.zeros_like(rec["val"])
                    adv = np.zeros_like(rec["val"])
                if adv is None or len(adv) != len(rec["val"]):
                    adv = np.zeros_like(rec["val"])
                delta = rec["rew"] + a.gamma * nv - rec["val"]
                adv = delta + a.gamma * a.lam * adv
                rec["adv"], rec["ret"] = adv.copy(), adv + rec["val"]
                nv = rec["val"]
                items.append(rec)
        agent.train()
        stats = []
        for ep_i in range(a.epochs):
            perm = np.random.permutation(len(items))
            for s in range(0, len(items), a.mb):
                mbi = [items[k] for k in perm[s:s + a.mb]]
                b = batch_obs([r["obs"] for r in mbi], dev)
                act = torch.from_numpy(np.concatenate([r["act"] for r in mbi])).to(dev)
                old = torch.from_numpy(np.concatenate([r["logp"] for r in mbi])).to(dev)
                adv = torch.from_numpy(np.concatenate([r["adv"] for r in mbi])).to(dev).float()
                ret = torch.from_numpy(np.concatenate([r["ret"] for r in mbi])).to(dev).float()
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mu, _ = agent.actor(b)
                mu = mu.float()
                std = agent.log_std.exp()
                logp = (-0.5 * ((act - mu) / std) ** 2 - agent.log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
                ratio = (logp - old).exp()
                pl = -torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean()
                v = agent.critic(teams_of([r["obs"] for r in mbi], dev))
                vl = ((v - ret) ** 2).mean()
                ent = (agent.log_std + 0.5 * math.log(2 * math.pi * math.e)).sum()
                loss = pl + 0.5 * vl - a.ent * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()
                stats.append((pl.item(), vl.item(), ((ratio - 1).abs() > a.clip).float().mean().item()))
        upd += 1
        st = np.mean(stats, 0)
        recent = ep_stats[-200:]
        rec = dict(update=upd, ticks=int(ticks), pl=round(float(st[0]), 4), vl=round(float(st[1]), 4),
                   clipfrac=round(float(st[2]), 3), episodes=len(ep_stats),
                   succ_recent=round(float(np.mean([r["success"] for r in recent])), 3) if recent else None,
                   rew_mean=round(float(np.mean([r["rew"].mean() for r in items])), 4),
                   std=[round(float(x), 3) for x in agent.log_std.exp().tolist()],
                   ticks_per_s=round((ticks - start_ticks) / (time.time() - t0), 1))
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if upd % 20 == 0 or ticks >= a.budget:
            torch.save(dict(model=agent.state_dict(), opt=opt.state_dict(), cfg=dict(d=256, hops=3), ticks=ticks, update=upd),
                       out / "last.pt")
    venv.close()


if __name__ == "__main__":
    main()
