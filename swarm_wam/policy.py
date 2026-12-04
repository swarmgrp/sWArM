"""Closed-loop sWArM controller for swarm_sim.episode.Episode (decentralised: every robot only uses its own
sensors and the messages it received).

Every `replan` ticks (8 = 0.53 s) all robots are batched through the same network on the GPU:
  * camera: current and t-2 frames (NumPy renderer of the simulator), ring, twist, anchor, previous command;
  * messages: the last plan each teammate broadcast (bus with one-tick delay, drop probability `p_drop`,
    radio range 5 m, K <= 6 nearest), with its age;
  * policy query -> 30-step chunk; the robot executes it until the next replan and broadcasts the kinematic
    rollout of the chunk at 0.53/1/2 s (its own frame) + its predicted phase.
Optional stall-gated selection (`select` = "model" | "random"): when the risk head predicts a stall above `tau`,
the robot samples M chunks and keeps the one whose imagined future progresses most towards the anchor without
predicted collision ("model"), or a random one ("random": the same-budget control).
"""
import numpy as np
import torch

from swarm_sim.baselines import rollout_chunk
from swarm_sim.tasks import encode, vocabulary
from swarm_wam.data import CHUNK, HOR, K, R_COMM, SCALE, to_ego, wrap
from swarm_wam.model import N_HOR, N_PHASE


class SwarmPolicy:
    def __init__(self, model, device="cuda", replan=8, steps=5, p_drop=0.0, select=None, tau=0.5, M=4, seed=0):
        self.model, self.device = model.eval(), device
        self.replan, self.steps, self.p_drop = replan, steps, p_drop
        self.select, self.tau, self.M = select, tau, M
        vocab = vocabulary()
        self.vocab_idx = {w: i for i, w in enumerate(vocab)}
        self.rng = np.random.default_rng(seed)
        self.n_select = 0

    def reset(self, ep):
        n = ep.n
        self.n = n
        self.frames = []                                   # last 3 camera renders [n, 48, 64, 3]
        self.chunk = np.zeros((n, CHUNK, 3), np.float32)
        self.t_plan = -10 ** 9
        self.prev_cmd = np.zeros((n, 3), np.float32)
        self.msgs = {}                                     # sender -> (tick sent, pose at send, plan [3, 2], phase [4])
        self.route = None
        if getattr(self.model.cfg, "use_route", False):    # route hint from the static map and the own goal
            from swarm_wam.route import RouteHints
            self.route = RouteHints(ep.m)

    def _batch(self, ep, tick):
        sim, n = ep.sim, self.n
        pose = sim.pose.copy()
        img_t = self.frames[-1]
        img_p = self.frames[-3] if len(self.frames) >= 3 else self.frames[0]
        image = np.concatenate([img_t, img_p], -1).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        ring = sim.ring() / 6.0
        anchor = ep.stage.anchor(pose)
        anchor[:, :2] /= 5.0
        words = np.array([encode(ep.instructions[k], self.vocab_idx) for k in ep.instr_idx], np.int64)
        plan = np.zeros((n, K, 2 * N_HOR), np.float32)
        phase = np.zeros((n, K, N_PHASE), np.float32)
        age = np.zeros((n, K), np.float32)
        rel = np.zeros((n, K, 3), np.float32)
        present = np.zeros((n, K), bool)
        for i in range(n):
            d = np.linalg.norm(pose[:, :2] - pose[i, :2], axis=1)
            d[i] = np.inf
            k = 0
            for j in np.argsort(d):
                if d[j] >= R_COMM or k >= K:
                    break
                if j not in self.msgs or self.rng.random() < self.p_drop:
                    continue
                ts, Pm, pl, ph = self.msgs[j]
                plan[i, k], phase[i, k], age[i, k] = pl.reshape(-1), ph, (tick - ts) / 15.0
                r = to_ego(Pm[:2], pose[i])
                rel[i, k] = (r[0], r[1], wrap(Pm[2] - pose[i, 2]))
                present[i, k] = True
                k += 1
        if self.route is not None:
            from swarm_wam.route import stage_goals
            route = self.route(stage_goals(ep.stage), pose)
        else:
            route = np.zeros((n, 3), np.float32)
        b = dict(image=image, ring=ring.astype(np.float32), twist=sim.vel / SCALE, anchor=anchor.astype(np.float32), route=route,
                 prev_action=self.prev_cmd / SCALE, words=words, nb_plan=plan, nb_phase=phase, nb_age=age,
                 nb_rel=rel, nb_present=present)
        return {k: torch.as_tensor(np.asarray(v), device=self.device) if not isinstance(v, torch.Tensor) else v
                for k, v in b.items()}

    def _select(self, b, chunks, risk, anchor_xy):
        """Stall-gated re-selection for the robots whose risk exceeds tau."""
        gate = (risk[:, 0] > self.tau).cpu().numpy()
        if not gate.any():
            return chunks
        idx = np.where(gate)[0]
        sub = {k: v[idx] for k, v in b.items()}
        best = chunks[idx].clone()
        if self.select == "random":
            cands = [self.model.act(sub, steps=self.steps)[0] for _ in range(self.M - 1)]
            pick = self.rng.integers(0, self.M, len(idx))
            for r, pk in enumerate(pick):
                if pk > 0:
                    best[r] = cands[pk - 1][r]
        else:
            cands = [best] + [self.model.act(sub, steps=self.steps)[0] for _ in range(self.M - 1)]
            score = []
            for c in cands:
                f, rk = self.model.imagine(sub, c, steps=self.steps)
                # progress: own predicted displacement towards the anchor at 2 s (residual + kinematic prior)
                own = f[:, 0, -1].cpu().numpy() + np.stack([rollout_chunk(np.zeros(3), c[r].cpu().numpy() * SCALE, HOR)[-1]
                                                            for r in range(len(idx))])
                an = anchor_xy[idx]
                prog = (own * an).sum(1) / np.maximum(np.linalg.norm(an, axis=1), 1e-3)
                score.append(prog - 2.0 * rk[:, 1].cpu().numpy() - 1.0 * rk[:, 0].cpu().numpy())
            pick = np.argmax(np.stack(score), 0)
            for r, pk in enumerate(pick):
                best[r] = cands[pk][r]
        self.n_select += len(idx)
        chunks = chunks.clone()
        chunks[idx] = best
        return chunks

    def command(self, ep, tick):
        self.frames.append(ep.sim.camera())
        self.frames = self.frames[-3:]
        if tick - self.t_plan >= self.replan:
            b = self._batch(ep, tick)
            chunks, risk, phase_p = self.model.act(b, steps=self.steps)
            if self.select:
                chunks = self._select(b, chunks, risk, b["anchor"][:, :2].cpu().numpy() * 5.0)
            self.chunk = chunks.float().cpu().numpy() * SCALE
            self.t_plan = tick
            ph = phase_p.float().cpu().numpy()
            pose = ep.sim.pose.copy()
            for i in range(self.n):                        # broadcast (received next tick by the others)
                roll = rollout_chunk(pose[i], self.chunk[i], HOR)
                self.msgs[i] = (tick + 1, pose[i].copy(), to_ego(roll, pose[i]), ph[i])
        k = min(tick - self.t_plan, CHUNK - 1)
        cmd = self.chunk[:, k].astype(np.float32)
        self.prev_cmd = cmd
        return cmd


class DaggerMux:
    """Interaction-focused takeovers: when a teammate comes within `near`,
    with probability `beta_near` the policy drives until the nearest teammate is beyond `release` or `max_s`;
    otherwise every `check_s` the policy drives `far_s` seconds with probability `beta_far`; `cool_s` of expert
    after each takeover."""

    def __init__(self, beta_near=0.7, beta_far=0.25, near=3.0, release=5.0, max_s=20.0, check_s=2.0, far_s=3.0,
                 cool_s=2.0, seed=0):
        self.__dict__.update(beta_near=beta_near, beta_far=beta_far, near=near, release=release, max_s=max_s,
                             check_s=check_s, far_s=far_s, cool_s=cool_s)
        self.rng = np.random.default_rng(seed)
        self.mode = None

    def __call__(self, ep, tick):
        n, t = ep.n, tick / 15.0
        if self.mode is None:
            self.mode = [("expert", 0.0, 0.0)] * n                # (mode, until / start, cooldown end)
            self.was_near = np.zeros(n, bool)
            self.next_check = np.full(n, self.check_s)
        p = ep.sim.pose[:, :2]
        d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(n) * 1e9
        dmin = d.min(1)
        drive = np.zeros(n, bool)
        for i in range(n):
            mode, a, cool = self.mode[i]
            if mode == "near":
                if dmin[i] > self.release or t - a > self.max_s:
                    self.mode[i] = ("expert", 0.0, t + self.cool_s)
                else:
                    drive[i] = True
            elif mode == "far":
                if t >= a:
                    self.mode[i] = ("expert", 0.0, t + self.cool_s)
                else:
                    drive[i] = True
            else:
                entering = dmin[i] < self.near and not self.was_near[i]
                if t >= cool and entering and self.rng.random() < self.beta_near:
                    self.mode[i] = ("near", t, 0.0)
                    drive[i] = True
                elif t >= cool and t >= self.next_check[i]:
                    self.next_check[i] = t + self.check_s
                    if self.rng.random() < self.beta_far:
                        self.mode[i] = ("far", t + self.far_s, 0.0)
                        drive[i] = True
            self.was_near[i] = dmin[i] < self.near
        return drive
