"""Decentralized graph actor shared by the graph-MAPPO baseline: per-robot encoder (TinyCNN as in sWArM + MLPs) and
graph message passing over the radio graph (K <= 6 nearest within 5 m, one-tick delayed messages).

  per robot   x_i = enc(camera, ring, anchor, route, words)
  hops        h^{k+1}_i = LN(h^k_i + MLP([h^k_i, mean_j MLP_e([h^k_j, fourier(rel_ij)])]))
"""
import math

import numpy as np
import torch
import torch.nn as nn

from swarm_wam.data import K, R_COMM, to_ego, wrap
from swarm_wam.model import TinyCNN, fourier

MAX_R = 10


class RobotEncoder(nn.Module):
    def __init__(self, d=128, vocab=128):
        super().__init__()
        self.cnn = TinyCNN(6, d)
        self.img = nn.Sequential(nn.Linear(12 * d, d), nn.SiLU())
        self.prop = nn.Sequential(nn.Linear(16 + 3 + 3, d), nn.SiLU(), nn.Linear(d, d))
        self.words = nn.EmbeddingBag(vocab, d, mode="mean", padding_idx=0)
        self.out = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d))

    def forward(self, image, ring, anchor, route, words):
        z = self.img(self.cnn(image).flatten(1))
        p = self.prop(torch.cat([ring, anchor, route], -1))
        w = self.words(words)
        return self.out(torch.cat([z, p, w], -1))


class Hop(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(d + 3 * 16, d), nn.SiLU(), nn.Linear(d, d))
        self.node = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.ln = nn.LayerNorm(d)

    def forward(self, h_dst, h_src, src, dst, rel):
        """h_dst [R, d] receivers, h_src [R, d] senders' features; edges src -> dst with rel [E, 3]."""
        m = self.edge(torch.cat([h_src[src], fourier(rel, 8)], -1))
        agg = torch.zeros(h_dst.shape, device=h_dst.device, dtype=m.dtype).index_add_(0, dst, m)
        cnt = torch.zeros(len(h_dst), 1, device=h_dst.device).index_add_(0, dst, torch.ones(len(dst), 1, device=h_dst.device))
        agg = agg / cnt.clamp(min=1)
        return self.ln(h_dst + self.node(torch.cat([h_dst, agg.to(h_dst.dtype)], -1)))


class GNNActor(nn.Module):
    def __init__(self, d=128, hops=2, out_dim=3):
        super().__init__()
        self.cfg = dict(d=d, hops=hops, out_dim=out_dim)
        self.enc = RobotEncoder(d)
        self.hops = nn.ModuleList([Hop(d) for _ in range(hops)])
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, out_dim))

    def forward(self, b, prev=None):
        """prev: list of the senders' features per hop input (deployment: previous tick); None = same tick."""
        h = self.enc(b["image"], b["ring"], b["anchor"], b["route"], b["words"])
        feats = [h]
        for k, hop in enumerate(self.hops):
            src_feat = h if prev is None else prev[k]
            h = hop(h, src_feat, b["src"], b["dst"], b["rel"])
            feats.append(h)
        return self.head(h), feats


# ------------------------------------------------------------------------------------------------ data
def graph_edges(P_send, P_recv):
    """Radio graph: receiver i hears the K nearest senders within R_COMM (sending-time positions).
    -> src, dst, rel [E, 3] (sender pose at sending time in the receiver's frame now)."""
    n = len(P_recv)
    src, dst, rel = [], [], []
    for i in range(n):
        d = np.linalg.norm(P_send[:, :2] - P_send[i, :2], axis=1)
        d[i] = np.inf
        for j in np.argsort(d)[:K]:
            if d[j] >= R_COMM:
                break
            r = to_ego(P_send[j, :2], P_recv[i])
            src.append(j); dst.append(i); rel.append((r[0] / 5.0, r[1] / 5.0, wrap(P_send[j, 2] - P_recv[i, 2]) / math.pi))
    return np.array(src, np.int64), np.array(dst, np.int64), np.array(rel, np.float32).reshape(-1, 3)
