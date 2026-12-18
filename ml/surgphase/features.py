import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import FrameDataset


@torch.no_grad()
def extract(model, df, root, batch_size=128, img_size=224, device="cpu", workers=0):
    """Run a fine-tuned CNN over df. Returns (features, tool_probs | None, phase_logits)."""
    model.eval().to(device)
    dl = DataLoader(FrameDataset(df, root, train=False, img_size=img_size),
                    batch_size=batch_size, shuffle=False, num_workers=workers)
    feats, tools, logits = [], [], []
    for x, _, _ in dl:
        tl, pl, f = model(x.to(device))
        feats.append(f.cpu().numpy())
        logits.append(pl.cpu().numpy())
        if tl is not None:
            tools.append(torch.sigmoid(tl).cpu().numpy())
    return np.concatenate(feats), (np.concatenate(tools) if tools else None), np.concatenate(logits)
