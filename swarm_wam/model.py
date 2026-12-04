"""sWArM: Swarm World-Action Model for teams of 5-10 simple robots (architecture only, UNTRAINED).

Decentralised, one shared network per robot, constant cost per robot whatever the team size:
  inputs   64x48 RGB camera (current + previous frame), odometry twist, 16-beam range ring, anchor (dx, dy, kind),
           instruction (<= 16 words, small vocabulary), previous action;
  messages from the K <= 6 nearest teammates within the radio range, received with a one-step delay:
           sender's announced plan = kinematic rollout of its chosen chunk at 0.5/1/2 s (6 values, its own frame),
           sender's predicted phase (4) and the message age; the receiver adds the relative pose. No opaque latent:
           every field is interpretable and can be checked against what the sender does next.
One flow-matching transformer generates two coupled streams with independent flow times (as in CoWAM):
  A  own 30-step chunk (2 s at 15 Hz) as 6 tokens of 5 steps;
  F  future positions (0.5/1/2 s) of itself and of each of its K neighbours, as residuals over constant velocity.
Queries: policy p(A|C), dynamics p(F|C,A), joint p(A,F|C). Heads: stall and collision probabilities over the chunk.
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_HOR = 3
N_PHASE = 4


@dataclass
class SwarmWAMConfig:
    d: int = 192
    layers: int = 4
    heads: int = 6
    k_neighbors: int = 6
    chunk: int = 30
    act_tok: int = 5
    act_dim: int = 3
    ring: int = 16
    vocab: int = 128
    max_words: int = 16
    img_hw: tuple = (48, 64)
    frames: int = 2
    dropout: float = 0.1
    p_policy: float = 0.5
    p_dynamics: float = 0.3          # joint gets the rest
    w_event: float = 4.0
    use_msg: bool = True             # ablation: no messages (neighbour tokens and neighbour futures masked)
    use_prev_action: bool = False    # the previous command is NOT an input (with it the policy copies itself)
    use_twist: bool = True           # measured body twist as input
    twist_drop: float = 0.5          # training-time dropout of the twist (whole vector, per sample)
    use_route: bool = False          # route hint (swarm_wam/route.py) as an extra proprio input

    def to_dict(self):
        return asdict(self)


def fourier(x, n=8):
    f = 2 ** torch.arange(n, device=x.device, dtype=x.dtype) * torch.pi
    return torch.cat([torch.sin(x[..., None] * f), torch.cos(x[..., None] * f)], -1).flatten(-2)


class TinyCNN(nn.Module):
    """48x64x(3*frames) -> 3x4 grid of d-dim tokens (12 tokens). About 0.4 M parameters at d=192."""

    def __init__(self, cin, d):
        super().__init__()
        ch = [cin, 32, 64, 96, 128]
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, stride=2, padding=1), nn.GroupNorm(8, b), nn.SiLU()]
        self.net = nn.Sequential(*layers)                         # 48x64 -> 3x4
        self.proj = nn.Linear(128, d)
        self.pos = nn.Parameter(torch.randn(12, d) * 0.02)

    def forward(self, x):                                         # x uint8-like float in [0, 1], [B, C, 48, 64]
        h = self.net(x).flatten(2).transpose(1, 2)                # [B, 12, 128]
        return self.proj(h) + self.pos


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 4 * d)
        nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)

    def forward(self, x, cond, pad):
        s1, b1, s2, b2 = self.ada(cond).chunk(4, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + self.att(h, h, h, key_padding_mask=pad, need_weights=False)[0]
        return x + self.ff(self.n2(x) * (1 + s2) + b2)


class SwarmWAM(nn.Module):
    def __init__(self, cfg: SwarmWAMConfig = SwarmWAMConfig()):
        super().__init__()
        self.cfg = c = cfg
        d = c.d
        self.cnn = TinyCNN(3 * c.frames, d)
        self.prop = nn.Sequential(nn.Linear(3 + c.ring + 2 + c.act_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.anchor_kind = nn.Embedding(3, d)
        if c.use_route:                                           # zero-initialised: a fine-tune starts unchanged
            self.route = nn.Linear(3, d)
            nn.init.zeros_(self.route.weight); nn.init.zeros_(self.route.bias)
        self.words = nn.Embedding(c.vocab, d, padding_idx=0)
        self.word_pos = nn.Parameter(torch.randn(c.max_words, d) * 0.02)
        msg_in = 2 * N_HOR + N_PHASE + 1 + 3 + 3 * 16             # plan, phase, age, rel pose, fourier
        self.msg = nn.Sequential(nn.Linear(msg_in, d), nn.SiLU(), nn.Linear(d, d))
        self.n_at = c.chunk // c.act_tok
        self.a_in = nn.Linear(c.act_tok * c.act_dim, d)
        self.a_pos = nn.Parameter(torch.randn(self.n_at, d) * 0.02)
        self.f_in = nn.Linear(2 * N_HOR, d)
        self.t_emb = nn.Sequential(nn.Linear(16, d), nn.SiLU(), nn.Linear(d, d))
        self.stream = nn.Embedding(6, d)                          # image, proprio, words, neighbour, action, future
        self.blocks = nn.ModuleList(Block(d, c.heads, c.dropout) for _ in range(c.layers))
        self.norm = nn.LayerNorm(d)
        self.a_out = nn.Linear(d, c.act_tok * c.act_dim)
        self.f_out = nn.Linear(d, 2 * N_HOR)
        self.risk = nn.Linear(d, 2)                               # stall, collision (own, over the chunk)
        self.phase = nn.Linear(d, N_PHASE)
        for m in (self.a_out, self.f_out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def context(self, b):
        c = self.cfg
        if not c.use_msg:
            b = dict(b, nb_present=torch.zeros_like(b["nb_present"]))
        img = self.cnn(b["image"])                                                # [B, 12, d]
        tw, pa = b["twist"], b["prev_action"]
        if not c.use_prev_action:
            pa = torch.zeros_like(pa)
        if not c.use_twist:
            tw = torch.zeros_like(tw)
        elif self.training and c.twist_drop > 0:
            keep = (torch.rand(tw.shape[0], 1, device=tw.device) >= c.twist_drop).to(tw.dtype)
            tw = tw * keep
        prop = self.prop(torch.cat([tw, b["ring"], b["anchor"][:, :2], pa], -1))
        prop = prop + self.anchor_kind(b["anchor"][:, 2].long())
        if c.use_route:
            prop = prop + self.route(b["route"])
        prop = prop[:, None]
        words = self.words(b["words"]) + self.word_pos                            # [B, W, d]
        rp = b["nb_rel"]                                                          # [B, K, 3]
        m = torch.cat([b["nb_plan"], b["nb_phase"], b["nb_age"][..., None], rp,
                       fourier(torch.stack([rp[..., :2].norm(dim=-1) / 5, torch.atan2(rp[..., 1], rp[..., 0]) / 3.1416,
                                            rp[..., 2] / 3.1416], -1))], -1)
        nb = self.msg(m)
        toks = [img, prop, words, nb]
        pads = [torch.zeros(img.shape[:2], dtype=torch.bool, device=img.device),
                torch.zeros(prop.shape[:2], dtype=torch.bool, device=img.device),
                b["words"] == 0, ~b["nb_present"]]
        sid = [0, 1, 2, 3]
        return toks, pads, sid

    def forward(self, b, a_t, tau_a, f_t, tau_f):
        """a_t [B, 30, 3]; f_t [B, 1+K, 3, 2] (own + neighbours, residual over constant velocity); tau [B]."""
        B = a_t.shape[0]
        toks, pads, sid = self.context(b)
        at = self.a_in(a_t.reshape(B, self.n_at, -1)) + self.a_pos
        ft = self.f_in(f_t.flatten(-2))
        nbp = b["nb_present"] if self.cfg.use_msg else torch.zeros_like(b["nb_present"])
        fpad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=a_t.device), ~nbp], 1)
        toks += [at, ft]
        pads += [torch.zeros(B, self.n_at, dtype=torch.bool, device=a_t.device), fpad]
        sid += [4, 5]
        x = torch.cat([t + self.stream.weight[s] for t, s in zip(toks, sid)], 1)
        pad = torch.cat(pads, 1)
        te_a = self.t_emb(fourier(tau_a[:, None], 8))[:, None]
        te_f = self.t_emb(fourier(tau_f[:, None], 8))[:, None]
        n_ctx = x.shape[1] - self.n_at - ft.shape[1]
        cond = torch.cat([torch.zeros(B, n_ctx, self.cfg.d, device=x.device), te_a.expand(-1, self.n_at, -1),
                          te_f.expand(-1, ft.shape[1], -1)], 1)
        for blk in self.blocks:
            x = blk(x, cond, pad)
        x = self.norm(x)
        xa, xf = x[:, n_ctx:n_ctx + self.n_at], x[:, n_ctx + self.n_at:]
        ego = x[:, 12]                                                            # the proprio token
        return dict(v_a=self.a_out(xa).reshape(B, self.cfg.chunk, self.cfg.act_dim),
                    v_f=self.f_out(xf).reshape(B, -1, N_HOR, 2),
                    risk=self.risk(ego), phase=self.phase(ego))

    def loss(self, b):
        """Policy query p(A|C): target = expert label `actions`. Dynamics query p(F|C,A): condition =
        EXECUTED chunk `actions_exec`, only on windows where it is consistent with the observed future (always
        true here because both are recorded; `exec_ok` marks expert-driven chunks for the joint query)."""
        c = self.cfg
        B, dev = b["actions"].shape[0], b["actions"].device
        u = torch.rand(B, device=dev)
        ta, tf = torch.rand(B, device=dev), torch.rand(B, device=dev)
        pol, dyn = u < c.p_policy, (u >= c.p_policy) & (u < c.p_policy + c.p_dynamics)
        joint = ~pol & ~dyn
        pol = pol | (joint & ~b["exec_ok"])          # joint needs label == executed chunk
        joint = joint & b["exec_ok"]
        tf = torch.where(pol, torch.zeros_like(tf), tf)
        ta = torch.where(dyn, torch.ones_like(ta), ta)
        a1 = torch.where(dyn[:, None, None], b["actions_exec"], b["actions"])
        f1 = b["f_res"]
        a0, f0 = torch.randn_like(a1), torch.randn_like(f1)
        out = self(b, ta[:, None, None] * a1 + (1 - ta[:, None, None]) * a0, ta,
                   tf[:, None, None, None] * f1 + (1 - tf[:, None, None, None]) * f0, tf)
        w = 1 + (c.w_event - 1) * b["event"].float()
        la = ((out["v_a"] - (a1 - a0)) ** 2).mean((1, 2))
        nbp = b["nb_present"].float() if c.use_msg else torch.zeros_like(b["nb_present"].float())
        fm = torch.cat([torch.ones(B, 1, device=dev), nbp], 1)
        lf = (((out["v_f"] - (f1 - f0)) ** 2).mean((2, 3)) * fm).sum(1) / fm.sum(1)
        flow = (w * ((ta < 1).float() * la + (~pol).float() * (tf < 1).float() * lf)).mean()
        lr = F.binary_cross_entropy_with_logits(out["risk"], b["risk"].float())
        lp = F.cross_entropy(out["phase"], b["phase"])
        total = flow + 0.5 * lr + 0.2 * lp
        return total, dict(flow=flow.item(), risk=lr.item(), phase=lp.item(),
                           q_policy=pol.float().mean().item(), q_dyn=dyn.float().mean().item())

    @torch.no_grad()
    def imagine(self, b, actions, steps=5):
        """Dynamics query: future residuals [B, 1+K, 3, 2] and risk probabilities [B, 2] for given chunks."""
        B, dev = actions.shape[0], actions.device
        f = torch.randn(B, 1 + self.cfg.k_neighbors, N_HOR, 2, device=dev)
        one = torch.ones(B, device=dev)
        for k in range(steps):
            out = self(b, actions, one, f, torch.full((B,), k / steps, device=dev))
            f = f + out["v_f"] / steps
        out = self(b, actions, one, f, one)
        return f, torch.sigmoid(out["risk"])

    @torch.no_grad()
    def act(self, b, steps=5):
        """Policy query: Euler integration of the chunk; returns chunk, risk and phase probabilities (message)."""
        c = self.cfg
        B, dev = b["twist"].shape[0], b["twist"].device
        a = torch.randn(B, c.chunk, c.act_dim, device=dev)
        f = torch.randn(B, 1 + c.k_neighbors, N_HOR, 2, device=dev)     # tau_f = 0: pure noise, as in training
        z = torch.zeros(B, device=dev)
        for k in range(steps):
            out = self(b, a, torch.full((B,), k / steps, device=dev), f, z)
            a = a + out["v_a"] / steps
        out = self(b, a, torch.ones(B, device=dev), f, z)
        return a, torch.sigmoid(out["risk"]), out["phase"].softmax(-1)


def random_batch(cfg, B, device="cpu"):
    """Shapes of one batch (B robots); used by the tests and as the interface contract for the data loader."""
    K, H, W = cfg.k_neighbors, *cfg.img_hw
    g = lambda *s: torch.randn(*s, device=device)
    words = torch.randint(1, cfg.vocab, (B, cfg.max_words), device=device)
    words[:, 10:] = 0
    return dict(image=torch.rand(B, 3 * cfg.frames, H, W, device=device), twist=g(B, 3), route=g(B, 3), ring=torch.rand(B, cfg.ring, device=device),
                anchor=torch.cat([g(B, 2), torch.randint(0, 3, (B, 1), device=device).float()], -1),
                prev_action=g(B, 3), words=words, nb_plan=g(B, K, 2 * N_HOR), nb_phase=torch.rand(B, K, N_PHASE, device=device),
                nb_age=torch.rand(B, K, device=device), nb_rel=g(B, K, 3),
                nb_present=torch.rand(B, K, device=device) > 0.3, actions=g(B, cfg.chunk, 3),
                actions_exec=g(B, cfg.chunk, 3), exec_ok=torch.rand(B, device=device) > 0.3,
                f_res=g(B, 1 + K, N_HOR, 2), event=torch.rand(B, device=device) > 0.7,
                risk=torch.rand(B, 2, device=device) > 0.9, phase=torch.randint(0, N_PHASE, (B,), device=device))
