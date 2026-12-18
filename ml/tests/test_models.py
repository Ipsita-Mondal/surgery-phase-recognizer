import numpy as np
import torch

from surgphase.models import EndoNet, PhaseLSTM, ResNetPhase
from surgphase.temporal import predict_lstm, train_lstm
from surgphase.train import multitask_loss


def test_endonet_shapes_with_tools():
    m = EndoNet(n_phases=7, n_tools=7, pretrained=False).eval()
    tl, pl, f = m(torch.randn(2, 3, 64, 64))
    assert tl.shape == (2, 7) and pl.shape == (2, 7) and f.shape == (2, 4096 + 7)


def test_endonet_without_tools_is_phase_only():
    m = EndoNet(n_phases=7, n_tools=0, pretrained=False).eval()
    tl, pl, f = m(torch.randn(2, 3, 64, 64))
    assert tl is None and pl.shape == (2, 7) and f.shape == (2, 4096)


def test_resnet_shapes():
    m = ResNetPhase(n_phases=7, pretrained=False).eval()
    tl, pl, f = m(torch.randn(2, 3, 64, 64))
    assert tl is None and pl.shape == (2, 7) and f.shape == (2, 2048)


def test_loss_skips_tool_term_when_absent():
    pl, ph = torch.randn(4, 7), torch.randint(0, 7, (4,))
    a = multitask_loss(None, pl, torch.zeros(4, 0), ph)
    b = torch.nn.functional.cross_entropy(pl, ph)
    assert torch.isclose(a, b)


def test_lstm_is_causal():
    m = PhaseLSTM(in_dim=8, hidden=16, n_phases=3).eval()
    x = torch.randn(1, 20, 8)
    y1 = m(x)
    x2 = x.clone()
    x2[:, 10:] = torch.randn(1, 10, 8)        # change only the future
    assert torch.allclose(y1[:, :10], m(x2)[:, :10], atol=1e-5)


def test_lstm_learns_a_separable_sequence():
    rng = np.random.RandomState(0)
    labels = np.repeat([0, 1, 2], 30)
    seq = np.eye(3)[labels] * 3 + rng.randn(90, 3) * 0.1
    model = train_lstm([seq], [labels], in_dim=3, n_phases=3, epochs=60, hidden=16)
    assert (predict_lstm(model, seq) == labels).mean() > 0.9
