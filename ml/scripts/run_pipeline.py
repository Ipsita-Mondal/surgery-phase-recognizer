"""Run EndoNet and ResNet-50+LSTM on one dataset and write a comparison report (JSON)."""
import argparse
import json
import os

import pandas as pd

from surgphase.constants import DATASETS
from surgphase.data import split_videos
from surgphase.pipeline import run_endonet, run_resnet_lstm
from surgphase.report import build_report
from surgphase.train import get_device

p = argparse.ArgumentParser()
p.add_argument("--root", required=True, help="frames root containing index.csv")
p.add_argument("--dataset", choices=list(DATASETS), required=True)
p.add_argument("--n-finetune", type=int, required=True, help="videos used to fine-tune the CNNs")
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--lstm-epochs", type=int, default=40)
p.add_argument("--batch-size", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--img-size", type=int, default=224)
p.add_argument("--folds", type=int, default=4)
p.add_argument("--temp", type=float, default=1.0, help="softmax temperature for SVM scores")
p.add_argument("--no-pretrained", action="store_true")
p.add_argument("--out", default="runs/report.json")
a = p.parse_args()

spec = DATASETS[a.dataset]
df = pd.read_csv(os.path.join(a.root, "index.csv"))
ft_vids, ev_vids = split_videos(df, a.n_finetune)
ft_df, ev_df = df[df.video.isin(ft_vids)], df[df.video.isin(ev_vids)].reset_index(drop=True)
print(f"{spec.name}: {len(ft_vids)} fine-tune / {len(ev_vids)} eval videos, device {get_device()}")
cfg = dict(epochs=a.epochs, lstm_epochs=a.lstm_epochs, batch_size=a.batch_size, lr=a.lr,
           img_size=a.img_size, folds=a.folds, temp=a.temp, pretrained=not a.no_pretrained)

print("== EndoNet ==")
endo = run_endonet(ft_df, ev_df, a.root, spec, cfg)
print("== ResNet-50 + LSTM ==")
res = run_resnet_lstm(ft_df, ev_df, a.root, spec, cfg)

meta = {"dataset": spec.name, "synthetic": spec.name == "synthetic", "n_finetune_videos": len(ft_vids),
        "n_eval_videos": len(ev_vids), "folds": a.folds, "epochs": a.epochs,
        "lstm_epochs": a.lstm_epochs, "img_size": a.img_size, "pretrained": not a.no_pretrained}
report = build_report(spec, ev_df, endo, res, meta)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(report, open(a.out, "w"))
for name, m in (("EndoNet", endo["metrics"]), ("ResNet+LSTM", res["metrics"])):
    for k, v in m.items():
        print(f"{name:12s} {k:12s} acc {v['accuracy']:.3f} prec {v['precision']:.3f} rec {v['recall']:.3f}")
if endo["tool_ap"]:
    print("EndoNet tool mean AP:", round(endo["tool_ap"]["MEAN"], 3))
