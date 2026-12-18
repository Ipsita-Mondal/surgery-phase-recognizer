"""Frame extraction, annotation indexing and video-level splits."""
import os

import cv2
import numpy as np
import pandas as pd

from .constants import CHOLEC80


def extract_frames(video_path, out_dir, fps=1, size=256):
    """Save ~`fps` frames per second as JPEGs. Returns the source frame indices kept."""
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(src_fps / fps))
    idx, kept = 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            cv2.imwrite(os.path.join(out_dir, f"{idx:07d}.jpg"), cv2.resize(frame, (size, size)))
            kept.append(idx)
        idx += 1
    cap.release()
    return kept


def build_index_cholec80(frames_root, ann_root, spec=CHOLEC80):
    """Build the index from Cholec80-style annotations.

    ASSUMED format (verify against the real files): <ann_root>/videoNN-phase.txt and
    videoNN-tool.txt, tab-separated with a header; first column is the frame index at 25 fps.
    Frames are expected at <frames_root>/videoNN/<frame:07d>.jpg (see extract_frames).
    """
    rows = []
    for name in sorted(os.listdir(frames_root)):
        if not os.path.isdir(os.path.join(frames_root, name)):
            continue
        ph = pd.read_csv(os.path.join(ann_root, f"{name}-phase.txt"), sep="\t")
        tl = pd.read_csv(os.path.join(ann_root, f"{name}-tool.txt"), sep="\t")
        m = ph.merge(tl, on=ph.columns[0], how="inner")
        fcol, pcol = m.columns[0], m.columns[1]
        for _, r in m.iterrows():
            f = int(r[fcol])
            path = os.path.join(name, f"{f:07d}.jpg")
            if not os.path.exists(os.path.join(frames_root, path)):
                continue
            row = {"video": name, "frame": f, "path": path, "phase": spec.phases.index(r[pcol])}
            row.update({f"tool_{i}": int(r[t]) for i, t in enumerate(spec.tools)})
            rows.append(row)
    return pd.DataFrame(rows)


def split_videos(df, n_finetune, seed=0):
    """Split BY VIDEO into a CNN fine-tuning set and an evaluation set (never by frame)."""
    vids = np.array(sorted(df.video.unique()))
    np.random.RandomState(seed).shuffle(vids)
    return sorted(vids[:n_finetune]), sorted(vids[n_finetune:])


def kfold_videos(videos, k=4, seed=0):
    """Yield (train_videos, test_videos) folds over a list of video names."""
    vids = np.array(sorted(videos))
    np.random.RandomState(seed).shuffle(vids)
    folds = np.array_split(vids, k)
    for i in range(k):
        yield (sorted(np.concatenate([folds[j] for j in range(k) if j != i])), sorted(folds[i]))


def tool_columns(df):
    """Names of the tool-presence columns present in an index (empty if none)."""
    return sorted((c for c in df.columns if c.startswith("tool_")), key=lambda c: int(c.split("_")[1]))
