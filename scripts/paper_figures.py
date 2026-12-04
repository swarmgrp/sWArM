"""Deployment figures for the sWArM paper (closed-loop episodes of a trained policy, drawn with PIL).

  python scripts/paper_figures.py --out paper/fig
Writes:
  deploy_<task>.png   one test episode per task (N = 8-10, obstructed worlds): whole trajectories, start (hollow),
                      end (filled), final goals (x), contacts (red dot on the trail)
  strip_<task>.png    three snapshots of one episode with a 3 s trail
  compare.png         the same test seed driven by the --base policy and by sWArM (replan 2)
  episodes.json       which seeds / outcomes were drawn
The policy samples its flow noise, so a re-run of a test seed can differ from the logged test outcome; for the
showcase panels the script tries the listed candidate seeds in order and keeps the first successful run.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swarm_sim.core import DT, PALETTE, RADIUS  # noqa: E402
from swarm_sim.episode import Episode, make_spec  # noqa: E402
from swarm_sim.tasks import Stage  # noqa: E402

import torch  # noqa: E402
from swarm_wam.model import SwarmWAM, SwarmWAMConfig  # noqa: E402
from swarm_wam.policy import SwarmPolicy  # noqa: E402
from swarm_wam.route import stage_goals  # noqa: E402

try:
    F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
    FB = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    FS = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
except OSError:
    F = FB = FS = ImageFont.load_default()


def load(ck, device="cpu"):
    c = torch.load(ck, map_location=device)
    m = SwarmWAM(SwarmWAMConfig(**c["cfg"])).to(device)
    m.load_state_dict(c["model"])
    return m


GOALS = {}
_anchor = Stage.anchor


def _anchor_rec(self, pose, clip=5.0):
    GOALS[_CUR["ep"].tick] = stage_goals(self).astype(np.float32)
    return _anchor(self, pose, clip)


_CUR = {}
Stage.anchor = _anchor_rec


def run(model, seed, n, task, pseed=0, replan=2, policy_cls=SwarmPolicy):
    torch.manual_seed(pseed)
    spec = make_spec(seed, n=n, task=task)
    pol = policy_cls(model, "cpu", replan=replan, seed=pseed)
    ep = Episode(spec, policy=pol, record=True)
    GOALS.clear(); _CUR["ep"] = ep
    res = ep.run()
    L = ep.log
    pose = np.asarray(L["pose"])
    goals = np.stack([GOALS.get(t + 1, GOALS.get(t, np.full((ep.n, 2), np.nan))) for t in range(len(pose))])
    segs = np.asarray(ep.sim.segs)
    return dict(ep=ep, pol=pol, spec=spec, res=res, pose=pose, goals=goals, contact=np.asarray(L["contact"]),
                wall=segs[: len(segs) - 4 * len(ep.deposits)], deps=list(ep.deposits), rot=False)


def rotate(D):
    """Rotate the whole scene by +90 deg (x, y) -> (-y, x), to lay a tall map out horizontally."""
    r = lambda a: np.stack([-a[..., 1], a[..., 0]], -1)
    pose = D["pose"].copy(); pose[..., :2] = r(pose[..., :2]); pose[..., 2] += np.pi / 2
    w = D["wall"]
    return dict(D, pose=pose, goals=r(D["goals"]), wall=np.concatenate([r(w[:, :2]), r(w[:, 2:4])], 1),
                deps=[(-y, x, h, c) for x, y, h, c in D["deps"]], rot=True)


SS = 3                                   # supersampling: draw at 3x and downscale (anti-aliased lines and text)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font(path, size):
    try:
        return ImageFont.truetype(path, int(size))
    except OSError:
        return ImageFont.load_default()


def _smooth(xy, w=11):
    """Centred moving average (w ticks = 0.73 s) for display only; the ends are kept exact."""
    if len(xy) < w:
        return xy
    k = np.ones(w) / w
    pad = np.concatenate([np.repeat(xy[:1], w // 2, 0), xy, np.repeat(xy[-1:], w // 2, 0)])
    out = np.stack([np.convolve(pad[:, d], k, "valid") for d in (0, 1)], -1)
    out[0], out[-1] = xy[0], xy[-1]
    return out


class Canvas:
    """Clean top-down drawing of an episode. Public coordinates (px, S, W, H) are those of the final image; the
    drawing is done at SS x resolution and downscaled."""
    FLOOR, GRID, WALL, INK, MUTED = (252, 252, 250), (236, 237, 233), (72, 76, 86), (28, 32, 40), (110, 114, 122)
    BAND = 52

    def __init__(self, D, W=1000, H=None, pad=1.2):
        ga = D["goals"].reshape(-1, 2); ga = ga[np.isfinite(ga).all(1)]
        pts = np.concatenate([D["pose"][..., :2].reshape(-1, 2), ga])
        lo, hi = pts.min(0) - pad, pts.max(0) + pad
        w = D["wall"]; wlo, whi = w[:, :2].min(0), w[:, :2].max(0)
        lo, hi = np.maximum(lo, wlo - 0.3), np.minimum(hi, whi + 0.3)
        self.S = W / (hi[0] - lo[0]) if H is None else min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1]))
        H = H or int(round((hi[1] - lo[1]) * self.S))
        c0 = (lo + hi) / 2
        self.lo = c0 - np.array([W, H]) / (2 * self.S); self.hi = c0 + np.array([W, H]) / (2 * self.S)
        H += self.BAND; self.hi[1] += self.BAND / self.S
        self.W, self.H, self.D = W, H, D
        self.f, self.fb, self.fs = _font(FONT, 22 * SS), _font(FONTB, 23 * SS), _font(FONT, 16 * SS)

    # ---------------------------------------------------------------- coordinates
    def px(self, p):
        return ((p[0] - self.lo[0]) * self.S, (self.hi[1] - p[1]) * self.S)

    def _p(self, p):
        x, y = self.px(p)
        return (x * SS, y * SS)

    def _down(self, im):
        return im.resize((self.W, self.H), Image.LANCZOS)

    # ---------------------------------------------------------------- layers
    def _base(self):
        im = Image.new("RGBA", (self.W * SS, self.H * SS), self.FLOOR + (255,)); d = ImageDraw.Draw(im)
        ww = 6 * SS
        for s in self.D["wall"]:
            a, b = self._p(s[:2]), self._p(s[2:])
            d.line([a, b], fill=self.WALL, width=ww)
            for q in (a, b):
                d.ellipse([q[0] - ww / 2, q[1] - ww / 2, q[0] + ww / 2, q[1] + ww / 2], fill=self.WALL)
        for x, y, h, col in self.D["deps"]:
            c = tuple(int(v) for v in col)
            a, b = self._p((x - h, y + h)), self._p((x + h, y - h))
            d.rounded_rectangle([a, b], radius=3 * SS, fill=c, outline=tuple(int(v * 0.65) for v in c), width=2 * SS)
        x0, y0 = 20 * SS, (self.H - 20) * SS                                  # 2 m scale bar
        d.line([(x0, y0), (x0 + 2 * self.S * SS, y0)], fill=self.INK, width=4 * SS)
        for xx in (x0, x0 + 2 * self.S * SS):
            d.line([(xx, y0 - 6 * SS), (xx, y0 + 6 * SS)], fill=self.INK, width=3 * SS)
        d.text((x0 + self.S * SS, y0 - 10 * SS), "2 m", fill=self.INK, font=self.fs, anchor="md")
        return im

    def base(self):
        return self._down(self._base()).convert("RGB")

    def _path(self, ov, xy, col, width=3.0, a0=110, a1=240, arrow=True):
        """Smoothed trajectory over a white halo, fading in from the start, one direction chevron."""
        xy = _smooth(xy)[::2]
        if len(xy) < 2:
            return
        P = [self._p(q) for q in xy]
        d = ImageDraw.Draw(ov)
        d.line(P, fill=(255, 255, 255, 215), width=int((width + 3.5) * SS), joint="curve")
        K = 14
        idx = np.linspace(0, len(P) - 1, K + 1).astype(int)
        for k in range(K):
            seg = P[idx[k]:idx[k + 1] + 1]
            if len(seg) > 1:
                al = int(a0 + (a1 - a0) * (k + 1) / K)
                d.line(seg, fill=col + (al,), width=int(width * SS), joint="curve")
        if arrow:
            L = np.cumsum(np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1)])
            if L[-1] > 1.5:
                j = int(np.searchsorted(L, 0.6 * L[-1]))
                j = min(max(j, 1), len(xy) - 1)
                v = xy[j] - xy[j - 1]
                if np.linalg.norm(v) > 1e-6:
                    v = v / np.linalg.norm(v); nrm = np.array([-v[1], v[0]])
                    tip = xy[j] + v * 0.22; b1 = xy[j] - v * 0.12 + nrm * 0.16; b2 = xy[j] - v * 0.12 - nrm * 0.16
                    d.polygon([self._p(tip), self._p(b1), self._p(b2)], fill=col + (245,), outline=(255, 255, 255, 230))

    def _goal(self, d, p, col, r=7):
        c = self._p(p); r *= SS
        for fc, wd in (((255, 255, 255, 235), 7 * SS), (col + (255,), 3 * SS)):
            d.line([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=fc, width=wd)
            d.line([c[0] - r, c[1] + r, c[0] + r, c[1] - r], fill=fc, width=wd)

    def _start(self, d, p, col):
        c = self._p(p); r = max(RADIUS * self.S, 5) * SS
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(255, 255, 255, 235), outline=col + (255,), width=int(2.5 * SS))

    def _robot(self, d, p, yaw, col, hit=False, label=None):
        c = self._p(p); r = max(RADIUS * self.S, 6) * SS
        d.ellipse([c[0] - r - 2 * SS, c[1] - r - 2 * SS, c[0] + r + 2 * SS, c[1] + r + 2 * SS],
                  fill=(220, 40, 40, 255) if hit else (255, 255, 255, 255))
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=col + (255,))
        q = (c[0] + 0.95 * r * np.cos(yaw), c[1] - 0.95 * r * np.sin(yaw))
        d.line([c, q], fill=(255, 255, 255, 255), width=int(2.5 * SS))
        if label:
            d.text((c[0] + r + 4 * SS, c[1] - r - 4 * SS), label, fill=self.INK, font=self.fs, anchor="ls")

    def _contact(self, d, p):
        c = self._p(p); r = 3.5 * SS
        d.ellipse([c[0] - r - SS, c[1] - r - SS, c[0] + r + SS, c[1] + r + SS], fill=(255, 255, 255, 230))
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(215, 35, 35, 255))

    def _band(self, d, title, right=None, ok=None):
        B = self.BAND * SS
        d.rectangle([0, 0, self.W * SS, B], fill=(255, 255, 255, 255))
        d.line([0, B, self.W * SS, B], fill=(225, 226, 222, 255), width=SS)
        task, _, rest = title.partition(" · ")
        rest = rest.replace("_", " ")
        d.text((14 * SS, B / 2), task, fill=self.INK, font=self.fb, anchor="lm")
        if rest:
            x = 14 * SS + d.textlength(task, font=self.fb) + 12 * SS
            d.text((x, B / 2), rest.replace(" · ", "   ·   "), fill=self.MUTED, font=self.f, anchor="lm")
        if right:
            w = d.textlength(right, font=self.fb)
            x1 = self.W * SS - 12 * SS; x0 = x1 - w - 26 * SS
            d.rounded_rectangle([x0, 9 * SS, x1, B - 9 * SS], radius=(B - 18 * SS) / 2,
                                fill=(46, 158, 106, 255) if ok else (210, 70, 70, 255))
            d.text(((x0 + x1) / 2, B / 2), right, fill=(255, 255, 255), font=self.fb, anchor="mm")

    def _legend(self, d, items):
        fs = self.fs; pad = 10 * SS; gap = 22 * SS; sw = 18 * SS
        ws = [sw + 6 * SS + d.textlength(t, font=fs) for _, t in items]
        Wl = sum(ws) + gap * (len(items) - 1) + 2 * pad; Hl = 30 * SS
        x1 = self.W * SS - 12 * SS; y1 = self.H * SS - 10 * SS; x0 = x1 - Wl; y0 = y1 - Hl
        d.rounded_rectangle([x0, y0, x1, y1], radius=8 * SS, fill=(255, 255, 255, 225), outline=(220, 222, 218, 255), width=SS)
        x = x0 + pad; cy = (y0 + y1) / 2
        for (kind, t), w in zip(items, ws):
            c = (x + sw / 2, cy); r = 6 * SS
            if kind == "start":
                d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(255, 255, 255), outline=self.MUTED, width=int(2.5 * SS))
            elif kind == "end":
                d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=self.MUTED)
            elif kind == "goal":
                d.line([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=self.MUTED, width=3 * SS)
                d.line([c[0] - r, c[1] + r, c[0] + r, c[1] - r], fill=self.MUTED, width=3 * SS)
            elif kind == "contact":
                d.ellipse([c[0] - 4 * SS, c[1] - 4 * SS, c[0] + 4 * SS, c[1] + 4 * SS], fill=(215, 35, 35))
            elif kind == "trail":
                d.line([c[0] - sw / 2, c[1], c[0] + sw / 2, c[1]], fill=self.MUTED, width=4 * SS)
            d.text((x + sw + 6 * SS, cy), t, fill=self.MUTED, font=fs, anchor="lm")
            x += w + gap

    # ---------------------------------------------------------------- figures
    def full(self, title):
        D = self.D; im = self._base(); ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        pose, n = D["pose"], D["ep"].n
        lead = D["spec"]["mission"].get("leader") if D["spec"]["task"] == "follow" else None
        cols = [tuple(int(c) for c in PALETTE[i % len(PALETTE)]) for i in range(n)]
        for i in range(n):
            self._path(ov, pose[:, i, :2], cols[i])
        d = ImageDraw.Draw(ov)
        ct = np.asarray(D["contact"]); onset = ct & ~np.vstack([np.zeros((1, n), bool), ct[:-1]])
        for i in range(n):
            for t in np.where(onset[:, i])[0]:
                self._contact(d, pose[t, i, :2])
        for i in range(n):
            self._start(d, pose[0, i, :2], cols[i])
            g = D["goals"][-1, i]
            if np.isfinite(g).all():
                self._goal(d, g, cols[i])
        for i in range(n):
            self._robot(d, pose[-1, i, :2], pose[-1, i, 2], cols[i], label="leader" if i == lead else None)
        r = D["res"]
        self._band(d, title, f"success {r['t_success']:.0f} s" if r["success"] else "time limit", r["success"])
        self._legend(d, [("start", "start"), ("end", "end"), ("goal", "goal"), ("contact", "contact")])
        return self._down(Image.alpha_composite(im, ov)).convert("RGB")

    def snap(self, t, title, trail=45):
        D = self.D; im = self._base(); ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        pose, n = D["pose"], D["ep"].n
        lead = D["spec"]["mission"].get("leader") if D["spec"]["task"] == "follow" else None
        cols = [tuple(int(c) for c in PALETTE[i % len(PALETTE)]) for i in range(n)]
        for i in range(n):
            tr = pose[max(0, t - trail):t + 1, i, :2]
            self._path(ov, tr, cols[i], width=4.2, a0=30, a1=220, arrow=False)
        d = ImageDraw.Draw(ov)
        for i in range(n):
            g = D["goals"][min(t, len(D["goals"]) - 1), i]
            if np.isfinite(g).all():
                self._goal(d, g, cols[i])
        for i in range(n):
            hit = bool(D["contact"][t, i]) if t < len(D["contact"]) else False
            self._robot(d, pose[t, i, :2], pose[t, i, 2], cols[i], hit=hit, label="leader" if i == lead else None)
        if title:
            self._band(d, title)
        return self._down(Image.alpha_composite(im, ov)).convert("RGB")


def hstack(ims, gap=12):
    W = sum(i.width for i in ims) + gap * (len(ims) - 1); H = max(i.height for i in ims)
    out = Image.new("RGB", (W, H), (255, 255, 255)); x = 0
    for i in ims:
        out.paste(i, (x, 0)); x += i.width + gap
    return out


SHOW = {   # task -> candidate (seed, n): test seeds where sWArM (replan 2) succeeded and the --base policy failed,
    # obstructed worlds
    "formation": [(9500147, 10), (9500051, 10), (9500075, 10)],
    "gather": [(9500055, 10), (9500103, 10), (9500127, 10)],
    "swap": [(9500327, 10), (9500471, 10), (9500855, 10)],
    "patrol": [(9500139, 10), (9500043, 10), (9500115, 10)],
    "sequence": [(9501127, 10), (9500599, 10), (9500719, 10)],
    "follow": [(9500778, 8), (9500562, 8), (9500082, 8)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/swarm/last.pt")
    ap.add_argument("--base", default="runs/dagger_r2/last.pt")
    ap.add_argument("--out", default="paper/fig")
    ap.add_argument("--tasks", nargs="*", default=list(SHOW))
    ap.add_argument("--compare", default="9500147,10,formation")
    ap.add_argument("--replan", type=int, default=2, help="sWArM replanning period (ticks)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log_p = out / "episodes.json"
    log = json.loads(log_p.read_text()) if log_p.exists() else {}
    model = load(a.ckpt)
    for task in a.tasks:
        D = None
        for seed, n in SHOW[task]:
            for ps in range(2):
                D = run(model, seed, n, task, ps, a.replan)
                print(task, seed, n, ps, D["res"]["success"], flush=True)
                if D["res"]["success"]:
                    break
            if D["res"]["success"]:
                break
        sp = D["spec"]
        if Canvas(D, W=1000).H > 1.2 * 1000:
            D = rotate(D)
        cv = Canvas(D, W=1000)
        cv.full(f"{task} · N = {sp['n']} · {sp['world']}" + (" (rotated 90°)" if D["rot"] else "")).save(out / f"deploy_{task}.png")
        T = len(D["pose"]); ts = [0, T // 3, (2 * T) // 3, T - 1]
        cv2 = Canvas(D, W=700)
        hstack([cv2.snap(t, f"t = {t * DT:.0f} s") for t in ts]).save(out / f"strip_{task}.png")
        log[task] = dict(seed=sp["seed"] if "seed" in sp else seed, n=sp["n"], world=sp["world"],
                         instruction=D["ep"].instructions[0], pseed=ps, replan=a.replan,
                         **{k: D["res"][k] for k in ("success", "t_success")})
        log_p.write_text(json.dumps(log, indent=1, default=float))
    if a.compare:
        seed, n, task = a.compare.split(","); seed, n = int(seed), int(n)
        ims = []
        for name, ck, rp in (("dagger_r2 (no route hint)", a.base, 8), ("sWArM", a.ckpt, a.replan)):
            D = run(load(ck), seed, n, task, 0, rp)
            print("compare", name, D["res"]["success"], flush=True)
            ims.append(Canvas(D, W=900, H=700).full(name))
            log["compare_" + ("swarm" if name.startswith("sWArM") else "dagger_r2")] = dict(seed=seed, n=n, task=task, world=D["spec"]["world"],
                                                     **{k: D["res"][k] for k in ("success", "t_success")})
        hstack(ims).save(out / "compare.png")
        log_p.write_text(json.dumps(log, indent=1, default=float))


if __name__ == "__main__":
    main()
