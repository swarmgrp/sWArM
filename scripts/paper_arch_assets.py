"""Real inputs and outputs of sWArM for the architecture figure (Fig. 2 of the paper).

  python scripts/paper_arch_assets.py --out paper/fig/arch
Runs one closed-loop test episode with sWArM (replanning every 2 ticks) and, at the first
replanning instant where a robot with its own goal hears >= 3 neighbours and its route hint points away from the
straight line to the goal, records exactly what that robot's network receives and returns:
  cam_t.png / cam_p.png  its two 64x48 camera frames (t and t-2), upscaled with nearest neighbour
  scene_*.png            the current frames of three teammates
  ring.png               its 16-beam range ring
  hint.png               static map, geodesic path, look-ahead point p (route hint) and the clipped anchor
  chunk.png              the executed 30-step chunk, rolled out in its body frame, broadcast points at 0.53/1/2 s
  futures.png            dynamics query: predicted positions of itself and its neighbours (prior + residual)
  topdown.png            the team at that instant, radio range (5 m) and the neighbours it hears
  task_<task>.png        thumbnails of the deployment figures (paper/fig/deploy_<task>.png)
  values.json            instruction, hint, anchor, messages, risk and phase probabilities
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_figures import FS, Canvas, load, run  # noqa: E402
from swarm_sim.baselines import rollout_chunk, rollout_twist  # noqa: E402
from swarm_sim.core import PALETTE, RADIUS  # noqa: E402
from swarm_sim.tasks import PHASES  # noqa: E402
from swarm_wam.data import HOR, SCALE, to_ego  # noqa: E402
from swarm_wam.policy import SwarmPolicy  # noqa: E402
from swarm_wam.route import RouteField, stage_goals  # noqa: E402

COL = lambda i: tuple(int(c) for c in PALETTE[i % len(PALETTE)])


class Probe(SwarmPolicy):
    cap = None

    def command(self, ep, tick):
        if Probe.cap is None and tick >= 90 and tick - self.t_plan >= self.replan and len(self.frames) >= 2:
            self.frames.append(ep.sim.camera())
            b = self._batch(ep, tick)
            self.frames.pop()
            pres = b["nb_present"].cpu().numpy().sum(1)
            route = b["route"].cpu().numpy(); an = b["anchor"].cpu().numpy()
            for i in np.argsort(-pres):
                if pres[i] < 3 or an[i, 2] == 0 or np.linalg.norm(route[i, :2]) < 0.3 or route[i, 2] < 0.15:
                    continue
                ang = math.degrees(abs(math.atan2(route[i, 1], route[i, 0]) - math.atan2(an[i, 1], an[i, 0])))
                if min(ang, 360 - ang) > 25:
                    Probe.cap = dict(tick=tick, i=int(i), b=b, frames=[f.copy() for f in self.frames[-2:]] + [ep.sim.camera()],
                                     pose=ep.sim.pose.copy(), vel=ep.sim.vel.copy(), ring=ep.sim.ring().copy(),
                                     goals=stage_goals(ep.stage).copy(), msgs=dict(self.msgs))
                    break
        out = super().command(ep, tick)
        if Probe.cap is not None and "chunk" not in Probe.cap and Probe.cap["tick"] == tick:
            Probe.cap["chunk"] = self.chunk.copy()
        return out


def up(img, s):
    return Image.fromarray(img).resize((img.shape[1] * s, img.shape[0] * s), Image.NEAREST)


def framed(img, s, col, w=5):
    im = up(img, s); out = Image.new("RGB", (im.width + 2 * w, im.height + 2 * w), col); out.paste(im, (w, w))
    return out


def ego_canvas(W, H, scale, origin):
    im = Image.new("RGB", (W, H), (255, 255, 255)); d = ImageDraw.Draw(im, "RGBA")
    px = lambda p: (origin[0] - p[1] * scale, origin[1] - p[0] * scale)     # body frame: x forward (up), y left
    return im, d, px


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/swarm/last.pt")
    ap.add_argument("--seed", type=int, default=9500055)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--task", default="gather")
    ap.add_argument("--out", default="paper/fig/arch")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = load(a.ckpt)
    D = run(model, a.seed, a.n, a.task, 0, 2, policy_cls=Probe)
    C = Probe.cap
    assert C is not None and "chunk" in C, "no suitable instant found"
    ep, i, t, b = D["ep"], C["i"], C["tick"], C["b"]
    P = C["pose"][i]
    print("episode", a.seed, D["res"]["success"], "robot", i, "tick", t, flush=True)

    # ---- cameras
    f_p, f_t = C["frames"][-3], C["frames"][-1]
    framed(f_t[i], 4, COL(i)).save(out / "cam_t.png"); framed(f_p[i], 4, COL(i)).save(out / "cam_p.png")
    d_all = np.linalg.norm(C["pose"][:, :2] - P[:2], axis=1); d_all[i] = np.inf
    others = [int(j) for j in np.argsort(d_all)[:3]]
    for k, j in enumerate(others):
        framed(f_t[j], 2, COL(j), 3).save(out / f"scene_{k}.png")

    # ---- range ring (body frame)
    im, d, px = ego_canvas(300, 300, 20, (150, 150))
    ring = C["ring"][i]
    for k, r in enumerate(ring):
        th = 2 * math.pi * k / len(ring)
        e = (r * math.cos(th), r * math.sin(th))
        hit = r < 5.99
        d.line([px((0, 0)), px(e)], fill=(60, 90, 160, 255) if hit else (170, 190, 220, 255), width=3)
        if hit:
            q = px(e); d.ellipse([q[0] - 5, q[1] - 5, q[0] + 5, q[1] + 5], fill=(200, 40, 40))
    d.ellipse([150 - RADIUS * 20 - 3, 150 - RADIUS * 20 - 3, 150 + RADIUS * 20 + 3, 150 + RADIUS * 20 + 3], fill=COL(i), outline=(0, 0, 0), width=2)
    d.line([px((0, 0)), px((0.6, 0))], fill=(0, 0, 0), width=4)
    im.save(out / "ring.png")

    # ---- route hint on the static map
    g = C["goals"][i]; m = ep.m
    rf = RouteField(m, g)
    lo = np.minimum(P[:2], g) - 2.0; hi = np.maximum(P[:2], g) + 2.0
    S = 360 / max(hi - lo)
    W_, H_ = int((hi[0] - lo[0]) * S), int((hi[1] - lo[1]) * S)
    im = Image.new("RGB", (W_, H_), (250, 250, 247)); d = ImageDraw.Draw(im, "RGBA")
    pxm = lambda p: ((p[0] - lo[0]) * S, (hi[1] - p[1]) * S)
    for s in D["wall"]:
        d.line([pxm(s[:2]), pxm(s[2:])], fill=(60, 60, 60), width=4)
    for x, y, h, col in D["deps"]:
        d.rectangle([pxm((x - h, y + h)), pxm((x + h, y - h))], fill=tuple(int(c) for c in col), outline=(40, 40, 40), width=2)
    rc = m.cell(P[None, :2])[0]; path = [m.xy(np.array([rc]))[0]]
    Dg = rf.D; Hh, Ww = Dg.shape
    for _ in range(600):                                              # steepest descent of the geodesic field
        r, c = rc; best = (Dg[r, c], r, c)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < Hh and 0 <= cc < Ww and Dg[rr, cc] < best[0]:
                    best = (Dg[rr, cc], rr, cc)
        if (best[1], best[2]) == (r, c):
            break
        rc = (best[1], best[2]); path.append(m.xy(np.array([rc]))[0])
    d.line([pxm(p) for p in path], fill=(240, 150, 30, 255), width=6)
    look, dist = rf.query(P[None, :2])
    an = ep.stage.anchor(C["pose"])[i]
    c0, s0 = math.cos(P[2]), math.sin(P[2])
    aw = P[:2] + np.array([c0 * an[0] - s0 * an[1], s0 * an[0] + c0 * an[1]])
    for k in range(0, 20, 2):                                          # dashed straight anchor
        q0 = P[:2] + (aw - P[:2]) * k / 20; q1 = P[:2] + (aw - P[:2]) * (k + 1) / 20
        d.line([pxm(q0), pxm(q1)], fill=(40, 90, 200, 255), width=4)
    gq = pxm(g); d.regular_polygon((gq[0], gq[1], 13), 5, fill=(220, 30, 30), outline=(0, 0, 0))
    lq = pxm(look[0]); d.ellipse([lq[0] - 8, lq[1] - 8, lq[0] + 8, lq[1] + 8], fill=(200, 40, 40), outline=(0, 0, 0), width=2)
    pq = pxm(P[:2]); r_ = RADIUS * S
    d.ellipse([pq[0] - r_, pq[1] - r_, pq[0] + r_, pq[1] + r_], fill=COL(i), outline=(0, 0, 0), width=2)
    d.line([pq, pxm(P[:2] + 0.5 * np.array([c0, s0]))], fill=(0, 0, 0), width=3)
    im.save(out / "hint.png")

    # ---- executed chunk (body frame) and broadcast points
    ch = C["chunk"][i]                                                # [30, 3] body twists (m/s, rad/s)
    allp = np.stack([rollout_chunk(np.zeros(3), ch, (k,))[0] for k in range(1, 31)])
    im, d, px = ego_canvas(300, 240, 120 / max(0.4, np.abs(allp).max()), (150, 215))
    d.ellipse([150 - 8, 215 - 8, 150 + 8, 215 + 8], fill=COL(i), outline=(0, 0, 0), width=2)
    for p in allp:
        q = px(p); d.ellipse([q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3], fill=(230, 110, 60))
    bp = rollout_chunk(np.zeros(3), ch, HOR)
    for p in bp:
        q = px(p); d.ellipse([q[0] - 8, q[1] - 8, q[0] + 8, q[1] + 8], outline=(40, 160, 140), width=4)
    im.save(out / "chunk.png")

    # ---- dynamics query: futures of self and neighbours (body frame), prior + residual
    an_ = torch.as_tensor(ch / SCALE, dtype=torch.float32)[None]
    sub = {k: v[i:i + 1] for k, v in b.items()}
    with torch.no_grad():
        f, risk = model.imagine(sub, an_, steps=5)
        o = model(sub, an_, torch.ones(1), f, torch.ones(1))
    phase = o["phase"].softmax(-1)[0].numpy(); risk = risk[0].numpy(); f = f[0].numpy()
    pose, vel = C["pose"], C["vel"]
    d_all = np.linalg.norm(pose[:, :2] - P[:2], axis=1); d_all[i] = np.inf
    heard = [int(j) for j in np.argsort(d_all) if d_all[j] < 5.0 and j in C["msgs"]][:6]
    pts = {i: to_ego(rollout_twist(P, vel[i], HOR), P) + f[0]}
    for k, j in enumerate(heard):
        pts[j] = to_ego(rollout_twist(pose[j], vel[j], HOR), P) + f[1 + k]
    cur = {j: to_ego(pose[j, :2][None], P)[0] for j in pts}
    ext = max(1.0, max(np.abs(np.concatenate([np.concatenate(list(pts.values())), np.stack(list(cur.values()))])).max(), 1.0))
    im, d, px = ego_canvas(320, 320, 140 / ext, (160, 160))
    for v in np.arange(-math.floor(ext), math.floor(ext) + 1):          # 1 m grid
        d.line([px((v, -ext)), px((v, ext))], fill=(230, 230, 230), width=1)
        d.line([px((-ext, v)), px((ext, v))], fill=(230, 230, 230), width=1)
    for j in pts:
        q0 = px(cur[j]); seq = [q0] + [px(p) for p in pts[j]]
        d.line(seq, fill=COL(j) + (200,), width=6)
        for q in seq[1:]:
            d.ellipse([q[0] - 8, q[1] - 8, q[0] + 8, q[1] + 8], fill=COL(j), outline=(0, 0, 0), width=2)
        r_ = RADIUS * 140 / ext
        d.ellipse([q0[0] - r_, q0[1] - r_, q0[0] + r_, q0[1] + r_], fill=COL(j) if j == i else (255, 255, 255), outline=COL(j), width=4)
    im.save(out / "futures.png")

    # ---- top-down team view at that instant
    cv = Canvas(D, W=620)
    im = cv.snap(t, ""); d = ImageDraw.Draw(im, "RGBA")
    c = cv.px(P[:2]); R = 5.0 * cv.S
    d.ellipse([c[0] - R, c[1] - R, c[0] + R, c[1] + R], outline=(40, 160, 140, 230), width=3, fill=(40, 160, 140, 25))
    for j in heard:
        d.line([c, cv.px(pose[j, :2])], fill=(40, 160, 140, 220), width=3)
    im = im.crop((0, Canvas.BAND, im.width, im.height))
    im.save(out / "topdown.png")

    # ---- task thumbnails
    for task in ("formation", "gather", "follow", "swap", "patrol", "sequence"):
        src = Image.open(f"paper/fig/deploy_{task}.png").convert("RGB")
        src = src.crop((0, Canvas.BAND, src.width, src.height))
        src.thumbnail((260, 200)); src.save(out / f"task_{task}.png")

    msgs = []
    for j in heard:
        ts, Pm, pl, ph = C["msgs"][j]
        msgs.append(dict(robot=j, plan=np.round(pl, 2).tolist(), phase=PHASES[int(np.argmax(ph))], age_s=round((t - ts) / 15, 2)))
    V = dict(seed=a.seed, world=D["spec"]["world"], n=a.n, task=a.task, robot=i, tick=t, t_s=round(t / 15, 2),
             instruction=ep.instructions[ep.instr_idx[i]], route=np.round(b["route"][i].numpy(), 2).tolist(),
             anchor=np.round(b["anchor"][i].numpy(), 2).tolist(), heard=heard, msgs=msgs,
             risk=dict(stall=round(float(risk[0]), 3), collision=round(float(risk[1]), 3)),
             phase={PHASES[k]: round(float(phase[k]), 3) for k in range(len(PHASES))},
             broadcast=np.round(bp, 2).tolist(), success=bool(D["res"]["success"]))
    (out / "values.json").write_text(json.dumps(V, indent=1)); print(json.dumps(V), flush=True)


if __name__ == "__main__":
    main()
