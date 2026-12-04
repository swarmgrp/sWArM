"""Video of sWArM (replanning every 2 ticks) on the paper's showcase test episodes.

  python scripts/paper_video.py --out paper/sWArM_deployment.mp4
Right: top-down view of the team (3 s trails, goals x, red rim = contact). Left: the 64x48 camera of every robot,
as the policy receives it (frame colour = robot colour). Uses the seeds / flow-noise seeds of paper/fig/episodes.json
(written by paper_figures.py), so the episodes are the ones drawn in the paper. Played at SPEED x real time.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
from paper_figures import F, FB, FS, Canvas, load, rotate, run  # noqa: E402
from swarm_sim.core import DT, PALETTE  # noqa: E402
from swarm_wam.policy import SwarmPolicy  # noqa: E402

W, H, LW = 1920, 1080, 560
FPS = 15


class CamPolicy(SwarmPolicy):
    """sWArM policy that also keeps the camera images it was given (every `keep`-th tick)."""
    keep = 3

    def reset(self, ep):
        self.cams = {}
        return super().reset(ep)

    def command(self, ep, tick):
        out = super().command(ep, tick)
        if tick % self.keep == 0:
            self.cams[tick] = self.frames[-1].copy()
        return out


def cam_panel(cams, n, t_s):
    im = Image.new("RGB", (LW, H), (24, 26, 30)); d = ImageDraw.Draw(im)
    d.text((20, 18), "What each robot sees", fill=(240, 240, 240), font=FB)
    d.text((20, 54), "own 64x48 camera, 90 deg field of view", fill=(170, 170, 170), font=FS)
    cw, ch = 224, 168; x0s = (24, 24 + cw + 40); y = 96
    for i in range(n):
        col = tuple(int(c) for c in PALETTE[i % len(PALETTE)])
        x = x0s[i % 2]; yy = y + (i // 2) * (ch + 26)
        img = Image.fromarray(cams[i]).resize((cw, ch), Image.NEAREST)
        d.rectangle([x - 4, yy - 4, x + cw + 3, yy + ch + 3], fill=col)
        im.paste(img, (x, yy))
        d.text((x, yy + ch + 4), f"robot {i}", fill=col, font=FS)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/swarm/last.pt")
    ap.add_argument("--episodes", default="paper/fig/episodes.json")
    ap.add_argument("--out", default="paper/sWArM_deployment.mp4")
    ap.add_argument("--speed", type=int, default=3)
    ap.add_argument("--tasks", nargs="*", default=["formation", "gather", "swap", "patrol", "sequence", "follow"])
    a = ap.parse_args()
    torch.set_num_threads(1)
    CamPolicy.keep = a.speed
    E = json.loads(Path(a.episodes).read_text())
    model = load(a.ckpt)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-preset", "medium", "-threads", "1", a.out], stdin=subprocess.PIPE)
    put = lambda im: ff.stdin.write(np.asarray(im.convert("RGB"), np.uint8).tobytes())

    def card(lines, secs=2.5):
        im = Image.new("RGB", (W, H), (24, 26, 30)); d = ImageDraw.Draw(im)
        for k, (txt, font, col) in enumerate(lines):
            w = d.textlength(txt, font=font); d.text(((W - w) / 2, 430 + 52 * k), txt, fill=col, font=font)
        for _ in range(int(secs * FPS)):
            put(im)

    card([("sWArM: decentralized world-action model", FB, (255, 255, 255)),
          ("route hint, replanning every 2 ticks (0.13 s)", F, (200, 200, 200)),
          ("closed-loop test episodes, every command from the learned policy", F, (200, 200, 200)),
          (f"played at {a.speed}x real time", F, (160, 160, 160))], 4)
    for task in a.tasks:
        e = E[task]
        D = run(model, e["seed"], e["n"], task, e.get("pseed", 0), e.get("replan", 2), policy_cls=CamPolicy)
        res = D["res"]; print(task, e["seed"], res["success"], res["t_success"], flush=True)
        if Canvas(D, W=W - LW).H > 1.2 * (W - LW):
            D = rotate(D)
        cv = Canvas(D, W=W - LW - 20, H=H - 150)
        base = cv.base(); cv.base = lambda: base.copy()
        sp = D["spec"]
        card([(f"{task}  ·  N = {sp['n']}  ·  {sp['world']}", FB, (255, 255, 255)),
              (f'instruction: "{D["ep"].instructions[0]}"', F, (200, 200, 200)),
              (f"test seed {e['seed']}", F, (160, 160, 160))])
        cams = D["pol"].cams
        T = len(D["pose"])
        for t in sorted(k for k in cams if k < T):
            frame = Image.new("RGB", (W, H), (250, 250, 247))
            frame.paste(cam_panel(cams[t], sp["n"], t * DT), (0, 0))
            title = f"{task} · N = {sp['n']} · {sp['world']}" + (" (rotated 90°)" if D["rot"] else "")
            frame.paste(cv.snap(t, title), (LW + 10, 70))
            d = ImageDraw.Draw(frame)
            d.text((LW + 20, 14), f'"{D["ep"].instructions[0]}"', fill=(30, 30, 30), font=F)
            st = f"t = {t * DT:5.1f} s   ({a.speed}x)"
            d.text((W - d.textlength(st, font=FB) - 24, 14), st, fill=(30, 30, 30), font=FB)
            put(frame)
        last = frame.copy(); d = ImageDraw.Draw(last)
        msg = f"success in {res['t_success']:.0f} s" if res["success"] else "time limit reached"
        d.text((W - d.textlength(msg, font=FB) - 24, H - 50), msg, fill=(20, 140, 40) if res["success"] else (190, 30, 30), font=FB)
        for _ in range(int(1.5 * FPS)):
            put(last)
    ff.stdin.close(); ff.wait()
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
