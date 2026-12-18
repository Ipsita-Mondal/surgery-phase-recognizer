import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class ResNetPhase(nn.Module):
    """ResNet-50 frame classifier. forward -> (None, phase_logits, 2048-d pooled feature),
    the same signature as EndoNet so one training loop serves both."""

    def __init__(self, n_phases=7, pretrained=True):
        super().__init__()
        base = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.fc_phase = nn.Linear(base.fc.in_features, n_phases)
        base.fc = nn.Identity()
        self.backbone = base

    def forward(self, x):
        feat = self.backbone(x)
        return None, self.fc_phase(feat), feat

    def new_params(self):
        return list(self.fc_phase.parameters())


class PhaseLSTM(nn.Module):
    """Causal (unidirectional) LSTM over per-frame CNN features -> per-frame phase logits."""

    def __init__(self, in_dim=2048, hidden=256, n_phases=7, layers=1, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.ReLU())
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_phases))

    def forward(self, x):  # x: [B, T, in_dim]
        out, _ = self.lstm(self.proj(x))
        return self.head(out)
