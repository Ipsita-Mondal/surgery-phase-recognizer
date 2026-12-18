import numpy as np

from surgphase.evaluate import phase_metrics, tool_ap


def test_phase_metrics_perfect():
    y = np.array([0, 0, 1, 1, 2])
    m = phase_metrics(y, y, n_phases=3)
    assert m["accuracy"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0


def test_phase_metrics_partial():
    m = phase_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), n_phases=2)
    assert m["accuracy"] == 0.75


def test_tool_ap_skips_absent_tools():
    y = np.array([[1, 0], [0, 0], [1, 0]])
    p = np.array([[0.9, 0.1], [0.2, 0.1], [0.8, 0.3]])
    ap = tool_ap(y, p, ["a", "b"])
    assert "b" not in ap and ap["a"] == 1.0 and ap["MEAN"] == 1.0
