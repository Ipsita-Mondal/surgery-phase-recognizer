import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import FrameDataset


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def multitask_loss(tool_logits, phase_logits, tools, phases, a=1.0, b=1.0):
    """L = a*L_tool + b*L_phase. Tool term is skipped when the model/dataset has no tools."""
    lp = F.cross_entropy(phase_logits, phases)
    if tool_logits is None or tools.numel() == 0:
        return b * lp
    return a * F.binary_cross_entropy_with_logits(tool_logits, tools) + b * lp


def fine_tune(model, df, root, epochs=5, batch_size=64, lr=1e-3, img_size=224,
              device=None, workers=0, log=print):
    """SGD fine-tuning. Pretrained layers use `lr`, new heads 10x. Hyperparameters are common
    fine-tuning defaults, not values from the EndoNet paper."""
    device = device or get_device()
    model.to(device)
    new = {id(p) for p in model.new_params()}
    opt = torch.optim.SGD(
        [{"params": [p for p in model.parameters() if id(p) not in new], "lr": lr},
         {"params": model.new_params(), "lr": lr * 10}], momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 2), gamma=0.1)
    dl = DataLoader(FrameDataset(df, root, train=True, img_size=img_size), batch_size=batch_size,
                    shuffle=True, num_workers=workers, drop_last=len(df) > batch_size)
    for ep in range(epochs):
        model.train()
        tot = n = 0
        for x, tools, ph in dl:
            x, tools, ph = x.to(device), tools.to(device), ph.to(device)
            tl, pl, _ = model(x)
            loss = multitask_loss(tl, pl, tools, ph)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        sched.step()
        log(f"epoch {ep + 1}/{epochs} loss {tot / n:.4f}")
    return model
