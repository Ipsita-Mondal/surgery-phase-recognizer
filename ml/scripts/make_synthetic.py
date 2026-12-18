"""Generate a tiny synthetic dataset (phase = background colour, tools = coloured squares) so the
whole pipeline can be smoke-tested without any real surgical data."""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--videos", type=int, default=8)
p.add_argument("--frames", type=int, default=70)
p.add_argument("--size", type=int, default=64)
a = p.parse_args()

rng = np.random.RandomState(0)
phase_col = rng.randint(40, 215, (7, 3))
tool_col = rng.randint(0, 255, (7, 3))
tool_p = rng.rand(7, 7) * 0.8 + 0.1          # P(tool present | phase)
rows = []
for v in range(a.videos):
    name = f"video{v + 1:02d}"
    os.makedirs(os.path.join(a.out, name), exist_ok=True)
    cuts = np.sort(rng.choice(np.arange(5, a.frames - 5), 6, replace=False))
    ph = np.searchsorted(cuts, np.arange(a.frames), side="right")   # phases 0..6 in order
    for f in range(a.frames):
        tools = (rng.rand(7) < tool_p[ph[f]]).astype(int)
        img = Image.new("RGB", (a.size, a.size),
                        tuple(int(c) for c in phase_col[ph[f]] + rng.randint(-15, 15, 3)))
        d = ImageDraw.Draw(img)
        for t in range(7):
            if tools[t]:
                x, y = 4 + (t % 4) * 15, 4 + (t // 4) * 28
                d.rectangle([x, y, x + 10, y + 10], fill=tuple(int(c) for c in tool_col[t]))
        path = os.path.join(name, f"{f:07d}.jpg")
        img.save(os.path.join(a.out, path))
        row = {"video": name, "frame": f, "path": path, "phase": int(ph[f])}
        row.update({f"tool_{i}": int(tools[i]) for i in range(7)})
        rows.append(row)
pd.DataFrame(rows).to_csv(os.path.join(a.out, "index.csv"), index=False)
print("wrote", len(rows), "frames")
