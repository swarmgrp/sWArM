"""Batched PyTorch port of the sWArM-Sim ray caster (camera 64x48 + 16-beam ring), for rendering training
images on the GPU from stored states. Same geometry and colours as swarm_sim/core.py (tests/test_render.py
checks equality against the NumPy renderer).

Scene batch (one row per sample):
  segs [B, S, 4] float, seg_col [B, S, 3] uint8-valued float, seg_h [B, S], seg_ok [B, S] bool
  robots [B, R, 3] poses of every robot in the scene, rob_ok [B, R] bool, rob_col [B, R, 3]
  ego [B] index of the observing robot in `robots`
"""
import math

import numpy as np
import torch

from .core import CAM_H, CAM_RANGE, CAM_W, FOV, PALETTE, RADIUS, RING, RING_RANGE, ROBOT_H

CAM_Z = 0.3


class WorldBank:
    """World segments (+ colours / heights) of every map, padded, on one device."""

    def __init__(self, maps, device):
        self.names = list(maps)
        self.idx = {n: k for k, n in enumerate(self.names)}
        S = max(len(m.world["segs"]) for m in maps.values())
        self.S = S
        segs = np.zeros((len(maps), S, 4), np.float32)
        ok = np.zeros((len(maps), S), bool)
        for k, n in enumerate(self.names):
            s = maps[n].world["segs"]
            segs[k, :len(s)] = s
            ok[k, :len(s)] = True
        self.segs = torch.from_numpy(segs).to(device)
        self.ok = torch.from_numpy(ok).to(device)
        self.device = device

    def scene(self, world_ids, deposits, robots, rob_ok, ego):
        """world_ids [B] long; deposits [B, D, 4] (x, y, half, colour index into DEP_COL) as numpy; robots [B, R, 3]."""
        from .worlds import DEPOSITS
        dev = self.device
        B = len(world_ids)
        wid = torch.as_tensor(world_ids, device=dev)
        segs, ok = self.segs[wid], self.ok[wid]
        col = torch.full((B, self.S, 3), 150.0, device=dev)
        h = torch.full((B, self.S), 1.2, device=dev)
        dep = torch.as_tensor(np.asarray(deposits, np.float32), device=dev)               # [B, D, 4]
        x, y, hh = dep[..., 0], dep[..., 1], dep[..., 2]
        corners = torch.stack([torch.stack([x - hh, y - hh], -1), torch.stack([x + hh, y - hh], -1),
                               torch.stack([x + hh, y + hh], -1), torch.stack([x - hh, y + hh], -1)], -2)  # [B,D,4,2]
        dsegs = torch.cat([corners, corners.roll(-1, -2)], -1).reshape(B, -1, 4)
        pal = torch.tensor([c for _, c in DEPOSITS], dtype=torch.float32, device=dev)
        dcol = pal[dep[..., 3].long()].repeat_interleave(4, 1)
        dh = torch.full(dsegs.shape[:2], 0.25, device=dev)
        return dict(segs=torch.cat([segs, dsegs], 1), seg_col=torch.cat([col, dcol], 1), seg_h=torch.cat([h, dh], 1),
                    seg_ok=torch.cat([ok, torch.ones(dsegs.shape[:2], dtype=torch.bool, device=dev)], 1),
                    robots=torch.as_tensor(np.asarray(robots, np.float32), device=dev),
                    rob_ok=torch.as_tensor(np.asarray(rob_ok), device=dev),
                    rob_col=torch.as_tensor(PALETTE.astype(np.float32), device=dev)[:robots.shape[1]].expand(B, -1, -1),
                    ego=torch.as_tensor(np.asarray(ego), device=dev).long())


def cast(sc, origins, angles, max_range):
    """origins [B, 2], angles [B, M] -> dist, colour [B, M, 3], height [B, M]."""
    o = origins[:, None, None, :]
    dvec = torch.stack([torch.cos(angles), torch.sin(angles)], -1)[:, :, None, :]       # [B, M, 1, 2]
    S = sc["segs"]
    a, e = S[:, None, :, :2], (S[..., 2:] - S[..., :2])[:, None]
    ao = a - o
    den = dvec[..., 0] * e[..., 1] - dvec[..., 1] * e[..., 0]
    den = torch.where(den.abs() < 1e-9, torch.full_like(den, 1e-9), den)
    t = (ao[..., 0] * e[..., 1] - ao[..., 1] * e[..., 0]) / den
    u = (ao[..., 0] * dvec[..., 1] - ao[..., 1] * dvec[..., 0]) / den
    valid = (t > 0) & (u >= 0) & (u <= 1) & sc["seg_ok"][:, None, :]
    t = torch.where(valid, t, torch.full_like(t, math.inf))
    dist, k = t.min(-1)
    col = torch.gather(sc["seg_col"], 1, k.reshape(k.shape[0], -1, 1).expand(-1, -1, 3)).reshape(*k.shape, 3)
    hgt = torch.gather(sc["seg_h"], 1, k.reshape(k.shape[0], -1)).reshape(k.shape)
    c = sc["robots"][:, None, :, :2] - o                                                 # [B, 1, R, 2]
    proj = (c * dvec).sum(-1)
    perp2 = (c * c).sum(-1) - proj ** 2
    hit = (perp2 < RADIUS ** 2) & (proj > 0) & sc["rob_ok"][:, None, :]
    R = sc["robots"].shape[1]
    self_mask = torch.arange(R, device=o.device)[None, None, :] == sc["ego"][:, None, None]
    tr = torch.where(hit & ~self_mask, proj - torch.sqrt(torch.clamp(RADIUS ** 2 - perp2, min=0)),
                     torch.full_like(proj, math.inf))
    dr, kr = tr.min(-1)
    rob = dr < dist
    dist = torch.where(rob, dr, dist)
    rcol = torch.gather(sc["rob_col"], 1, kr.reshape(kr.shape[0], -1, 1).expand(-1, -1, 3)).reshape(*kr.shape, 3)
    col = torch.where(rob[..., None], rcol, col)
    hgt = torch.where(rob, torch.full_like(hgt, ROBOT_H), hgt)
    return torch.clamp(dist, max=max_range), col, hgt


def camera(sc, pose):
    """pose [B, 3] of the observer -> images [B, 3, 48, 64] in [0, 1] (same pixels as core.World.camera / 255)."""
    dev = pose.device
    rel = torch.linspace(FOV / 2, -FOV / 2, CAM_W, device=dev)
    ang = pose[:, 2:3] + rel[None]
    dist, col, hgt = cast(sc, pose[:, :2], ang, CAM_RANGE)
    dist = dist * torch.cos(rel)[None]
    f = (CAM_W / 2) / math.tan(FOV / 2)
    rows = torch.arange(CAM_H, device=dev, dtype=torch.float32)[None, :, None] - CAM_H / 2 + 0.5
    dd = torch.clamp(dist, min=0.05)[:, None, :]
    top = -(hgt - CAM_Z)[:, None, :] * f / dd
    bot = CAM_Z * f / dd
    inside = (rows >= top) & (rows <= bot) & (dist < CAM_RANGE)[:, None, :]
    shade = torch.clamp(1.2 - dist / CAM_RANGE, 0.25, 1.0)[:, None, :, None]
    bg = torch.where(rows[..., None] > 0, torch.tensor(90.0, device=dev), torch.tensor(200.0, device=dev))
    obj = torch.floor(col[:, None, :, :] * shade).expand(-1, CAM_H, -1, -1)               # [B, 48, 64, 3]
    img = torch.where(inside[..., None], obj, bg.expand_as(obj))
    return img.permute(0, 3, 1, 2) / 255.0


def ring(sc, pose):
    ang = pose[:, 2:3] + torch.linspace(0, 2 * math.pi, RING + 1, device=pose.device)[:-1][None]
    return cast(sc, pose[:, :2], ang, RING_RANGE)[0]                                     # [B, 16] metres
