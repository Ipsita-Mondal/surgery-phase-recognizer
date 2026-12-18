"""Prepare any phase-labelled video dataset (e.g. AutoLaparo) into an index.csv.

Expects one video per file in --videos and one label CSV per video in --labels named
<video>.csv with columns `frame` (source frame index) and `phase` (int, or a name from the
dataset spec). Convert the dataset's native annotation files to this layout first; the
AutoLaparo native format has not been verified here.
Usage: python scripts/prepare_generic.py --dataset autolaparo --videos DIR --labels DIR --out DIR
"""
import argparse
import os

import pandas as pd

from surgphase.constants import DATASETS
from surgphase.data import extract_frames

p = argparse.ArgumentParser()
p.add_argument("--dataset", choices=list(DATASETS), required=True)
p.add_argument("--videos", required=True)
p.add_argument("--labels", required=True)
p.add_argument("--out", required=True)
p.add_argument("--fps", type=int, default=1)
a = p.parse_args()
spec = DATASETS[a.dataset]
rows = []
for f in sorted(os.listdir(a.videos)):
    if not f.lower().endswith((".mp4", ".avi", ".mov")):
        continue
    name = os.path.splitext(f)[0]
    kept = set(extract_frames(os.path.join(a.videos, f), os.path.join(a.out, name), fps=a.fps))
    lab = pd.read_csv(os.path.join(a.labels, f"{name}.csv"))
    for _, r in lab.iterrows():
        if int(r["frame"]) in kept:
            ph = r["phase"]
            ph = spec.phases.index(ph) if isinstance(ph, str) and not ph.isdigit() else int(ph)
            rows.append({"video": name, "frame": int(r["frame"]),
                         "path": os.path.join(name, f"{int(r['frame']):07d}.jpg"), "phase": ph})
    print("prepared", name)
pd.DataFrame(rows).to_csv(os.path.join(a.out, "index.csv"), index=False)
print(len(rows), "labelled frames")
