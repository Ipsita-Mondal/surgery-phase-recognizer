import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


def tool_ap(y_true, y_prob, tool_names):
    """Per-tool average precision plus MEAN. Tools never present in y_true are skipped."""
    ap = {t: float(average_precision_score(y_true[:, i], y_prob[:, i]))
          for i, t in enumerate(tool_names) if y_true[:, i].any()}
    ap["MEAN"] = float(np.mean(list(ap.values()))) if ap else float("nan")
    return ap


def phase_metrics(y_true, y_pred, n_phases=7):
    p, r, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_phases)), average=None, zero_division=0)
    return {"accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
            "precision": float(p.mean()), "recall": float(r.mean()),
            "per_phase_precision": p.tolist(), "per_phase_recall": r.tolist()}
