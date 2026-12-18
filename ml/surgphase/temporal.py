"""Training/inference for the LSTM temporal model on per-frame CNN features."""
import numpy as np
import torch
import torch.nn.functional as F

from .models import PhaseLSTM


def train_lstm(seqs, labels, in_dim, n_phases=7, epochs=40, window=64, batch=16, lr=1e-3,
               hidden=256, device="cpu", seed=0):
    """seqs: list of [T_i, D] float arrays; labels: list of [T_i] int arrays.
    Trains on random windows (length <= `window`) of the per-video sequences."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = PhaseLSTM(in_dim, hidden, n_phases).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for _ in range(max(1, sum(len(s) for s in seqs) // (window * batch))):
            xs, ys = [], []
            for _ in range(batch):
                i = int(torch.randint(len(seqs), (1,), generator=g))
                w = min(window, len(seqs[i]))
                s = int(torch.randint(len(seqs[i]) - w + 1, (1,), generator=g))
                xs.append(seqs[i][s:s + w])
                ys.append(labels[i][s:s + w])
            w = min(len(x) for x in xs)
            x = torch.tensor(np.stack([a[:w] for a in xs]), dtype=torch.float32, device=device)
            y = torch.tensor(np.stack([a[:w] for a in ys]), dtype=torch.long, device=device)
            loss = F.cross_entropy(model(x).reshape(-1, n_phases), y.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict_lstm(model, seq, device="cpu"):
    """Causal prediction over a full video: step t only sees frames <= t."""
    model.eval()
    x = torch.tensor(seq, dtype=torch.float32, device=device)[None]
    return model(x)[0].argmax(-1).cpu().numpy()
