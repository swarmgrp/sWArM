"""Figure for the proposal: 10 robots in a circle formation in colored_warehouse, top-down + four 64x48 views.
Pure PIL (no matplotlib in the container)."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from swarm_sim.core import PALETTE, World, load_world

OUT = Path(__file__).resolve().parents[1] / "docs" / "proposal"
w = load_world("colored_warehouse")
x0, y0, x1, y1 = w["extent"]
c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
deps = [(c[0] + 3.2, c[1] + 2.4, 0.4, (40, 170, 60)), (c[0] - 3.4, c[1] + 2.2, 0.4, (40, 90, 220)),
        (c[0] + 0.2, c[1] - 3.6, 0.4, (240, 140, 30))]
n = 10
sim = World(w, n, ["diff", "omni"] * 5, deps)
ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 10
sim.pose[:, 0] = c[0] + 0.9 * np.cos(ang)
sim.pose[:, 1] = c[1] + 0.9 * np.sin(ang)
sim.pose[:, 2] = ang + np.pi + 0.15
sim._resolve()
img = sim.camera()

S, half = 60, np.array([5.5, 4.5])                       # px per metre, view half-size (m)
W, H = int(2 * half[0] * S), int(2 * half[1] * S)
top = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(top)
px = lambda p: ((p[0] - c[0] + half[0]) * S, (half[1] - (p[1] - c[1])) * S)
for s in w["segs"]:
    d.line([px(s[:2]), px(s[2:])], fill=(90, 90, 90), width=2)
for x, y, h, col in deps:
    a, b = px((x - h, y + h)), px((x + h, y - h))
    d.rectangle([a, b], fill=tuple(col))
for i in range(n):
    p = px(sim.pose[i, :2]); r = 0.18 * S
    d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=tuple(int(v) for v in PALETTE[i]), outline="black")
    q = px(sim.pose[i, :2] + 0.45 * np.array([np.cos(sim.pose[i, 2]), np.sin(sim.pose[i, 2])]))
    d.line([p, q], fill="black", width=2)
    d.text((p[0] + 12, p[1] - 20), str(i), fill="black")
views = []
for i in [0, 3, 5, 8]:
    v = Image.fromarray(img[i]).resize((64 * 5, 48 * 5), Image.NEAREST)
    fr = Image.new("RGB", (v.width + 12, v.height + 12), tuple(int(x) for x in PALETTE[i]))
    fr.paste(v, (6, 6)); views.append(fr)
vw, vh = views[0].size
canvas = Image.new("RGB", (W + 2 * vw + 30, max(H, 2 * vh + 10)), "white")
canvas.paste(top, (0, (canvas.height - H) // 2))
for k, v in enumerate(views):
    canvas.paste(v, (W + 10 + (k % 2) * (vw + 10), (k // 2) * (vh + 10)))
canvas.save(OUT / "scene.png")
print("ok", canvas.size, sim.collisions)
