"""Assemble pipeline outputs into one JSON-serialisable report (also consumed by the web app)."""
import numpy as np


def _list(a, nd=None):
    a = np.asarray(a)
    return np.round(a, nd).tolist() if nd is not None else a.tolist()


def build_report(spec, ev_df, endo, resnet, meta):
    from .data import tool_columns
    tcols = tool_columns(ev_df)
    videos = {}
    for v in sorted(ev_df.video.unique()):
        m = (ev_df.video == v).values
        entry = {"labels": _list(ev_df.phase.values[m]),
                 "preds": {"endonet_svm": _list(endo["preds"]["svm"][m]),
                           "endonet_hmm_offline": _list(endo["preds"]["hmm_offline"][m]),
                           "endonet_hmm_online": _list(endo["preds"]["hmm_online"][m]),
                           "resnet_frame": _list(resnet["preds"]["frame"][m]),
                           "resnet_lstm": _list(resnet["preds"]["lstm"][m])}}
        if endo["tool_prob"] is not None:
            entry["tool_prob"] = _list(endo["tool_prob"][m], 3)
            entry["tool_true"] = _list(ev_df[tcols].values[m])
        videos[v] = entry
    return {
        "meta": meta, "phases": list(spec.phases), "tools": list(spec.tools),
        "models": {
            "endonet": {"label": "EndoNet (AlexNet + SVM + HMM)", "metrics": endo["metrics"],
                        "tool_ap": endo["tool_ap"]},
            "resnet_lstm": {"label": "ResNet-50 + LSTM", "metrics": resnet["metrics"]},
        },
        "videos": videos,
    }
