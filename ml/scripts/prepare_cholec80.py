"""Extract 1 fps frames from Cholec80 videos and build index.csv.
Usage: python scripts/prepare_cholec80.py --videos DIR --ann DIR --out DIR"""
import argparse
import os

from surgphase.data import build_index_cholec80, extract_frames

p = argparse.ArgumentParser()
p.add_argument("--videos", required=True)
p.add_argument("--ann", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
for f in sorted(os.listdir(a.videos)):
    if f.lower().endswith((".mp4", ".avi")):
        name = os.path.splitext(f)[0]
        extract_frames(os.path.join(a.videos, f), os.path.join(a.out, name), fps=1)
        print("extracted", name)
df = build_index_cholec80(a.out, a.ann)
df.to_csv(os.path.join(a.out, "index.csv"), index=False)
print(len(df), "labelled frames,", df.video.nunique(), "videos")
