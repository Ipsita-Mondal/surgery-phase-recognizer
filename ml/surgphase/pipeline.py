"""Both model pipelines under one protocol.

1. Fine-tune the CNN on the fine-tuning videos only.
2. Extract features for the evaluation videos.
3. k-fold cross-validation over the evaluation videos for the temporal stage (SVM+HMM or LSTM),
   so no temporal model is ever tested on videos it was trained on.
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data import kfold_videos, tool_columns
from .evaluate import phase_metrics, tool_ap
from .features import extract
from .hmm import PhaseHMM
from .models import EndoNet, ResNetPhase
from .temporal import predict_lstm, train_lstm
from .train import fine_tune, get_device


def _video_masks(ev, videos):
    return {v: (ev.video == v).values for v in videos}


def run_endonet(ft_df, ev_df, root, spec, cfg, log=print):
    device = get_device()
    n_tools = len(tool_columns(ft_df))
    model = EndoNet(len(spec.phases), n_tools, pretrained=cfg["pretrained"])
    fine_tune(model, ft_df, root, cfg["epochs"], cfg["batch_size"], cfg["lr"], cfg["img_size"],
              device, log=log)
    X, tool_prob, _ = extract(model, ev_df, root, img_size=cfg["img_size"], device=device)
    y = ev_df.phase.values
    videos = sorted(ev_df.video.unique())
    masks = _video_masks(ev_df, videos)
    preds = {k: np.full(len(ev_df), -1) for k in ("svm", "hmm_offline", "hmm_online")}
    for tr, te in kfold_videos(videos, cfg["folds"]):
        mtr = np.isin(ev_df.video.values, tr)
        sc = StandardScaler().fit(X[mtr])
        svm = LinearSVC(C=1.0, max_iter=5000).fit(sc.transform(X[mtr]), y[mtr])  # one-vs-rest
        scores = svm.decision_function(sc.transform(X))
        hmm = PhaseHMM(len(spec.phases), temp=cfg["temp"]).fit([y[masks[v]] for v in tr])
        for v in te:
            m = masks[v]
            preds["svm"][m] = scores[m].argmax(1)
            preds["hmm_offline"][m] = hmm.viterbi(scores[m])
            preds["hmm_online"][m] = hmm.forward_online(scores[m])
    out = {"metrics": {k: phase_metrics(y, p, len(spec.phases)) for k, p in preds.items()},
           "tool_ap": None, "preds": preds, "tool_prob": tool_prob}
    if tool_prob is not None:
        out["tool_ap"] = tool_ap(ev_df[tool_columns(ev_df)].values, tool_prob, spec.tools)
    return out


def run_resnet_lstm(ft_df, ev_df, root, spec, cfg, log=print):
    device = get_device()
    model = ResNetPhase(len(spec.phases), pretrained=cfg["pretrained"])
    fine_tune(model, ft_df, root, cfg["epochs"], cfg["batch_size"], cfg["lr"], cfg["img_size"],
              device, log=log)
    X, _, logits = extract(model, ev_df, root, img_size=cfg["img_size"], device=device)
    y = ev_df.phase.values
    videos = sorted(ev_df.video.unique())
    masks = _video_masks(ev_df, videos)
    preds = {"frame": logits.argmax(1), "lstm": np.full(len(ev_df), -1)}
    for tr, te in kfold_videos(videos, cfg["folds"]):
        mtr = np.isin(ev_df.video.values, tr)
        sc = StandardScaler().fit(X[mtr])
        lstm = train_lstm([sc.transform(X[masks[v]]) for v in tr], [y[masks[v]] for v in tr],
                          X.shape[1], len(spec.phases), epochs=cfg["lstm_epochs"], device=device)
        for v in te:
            preds["lstm"][masks[v]] = predict_lstm(lstm, sc.transform(X[masks[v]]), device)
    return {"metrics": {k: phase_metrics(y, p, len(spec.phases)) for k, p in preds.items()},
            "preds": preds}
