# Surgery phase recognizer

Recognise the phase of a laparoscopic operation from its video, and compare two approaches on
the same protocol:

| | EndoNet (Twinanda et al., 2016) | ResNet-50 + LSTM |
|---|---|---|
| Frame model | AlexNet, multi-task: tool presence + phase | ResNet-50, phase only |
| Temporal model | linear SVM, then an HMM | causal LSTM over frame features |
| Tool detection | yes | no |

The repo has two parts: `ml/` (PyTorch pipeline) and `web/` (Next.js dashboard and demo).

> **Status: research prototype.** The results shown in the web app are from a generated
> *synthetic* dataset (coloured backgrounds), not real surgery. They prove the pipeline runs end
> to end; they say nothing about real-world accuracy. Not a medical device.

## Layout

```
ml/        surgphase package, scripts, tests
web/       Next.js app (overview, model comparison, scrubbable demo, about)
.github/   CI: Python tests, web lint + build
```

## Quickstart: ML

```bash
cd ml
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Smoke test on synthetic data (a few minutes on a laptop, no dataset needed):

```bash
python scripts/make_synthetic.py --out data/synth --videos 12 --frames 90
python scripts/run_pipeline.py --root data/synth --dataset synthetic --n-finetune 6 \
  --epochs 4 --img-size 64 --batch-size 32 --folds 3 --no-pretrained --out runs/report.json
python scripts/export_web.py --report runs/report.json
```

### Evaluation protocol

Splits are by video, never by frame. Both CNNs are fine-tuned on one set of videos. The temporal
stage (SVM + HMM, or LSTM) is k-fold cross-validated on a disjoint set of videos, so no temporal
model is tested on videos it trained on. Reported: accuracy, mean precision and recall per
variant, per-phase recall, and EndoNet tool-detection AP where tool labels exist.

## Quickstart: web

```bash
cd web
npm install
npm run dev      # http://localhost:3000
```

The app reads `web/src/data/report.json`. Re-export it with `ml/scripts/export_web.py` after a run.

## Real datasets

Neither dataset can be downloaded freely; request access from the authors and respect the licence.

- **Cholec80** (cholecystectomy; 7 phases, 7 tools). Request from the CAMMA group, Strasbourg.
  Prepare with `ml/scripts/prepare_cholec80.py`. The annotation parser assumes the usual
  `videoNN-phase.txt` / `videoNN-tool.txt` layout and has **not** been tested on the real files.
- **AutoLaparo** (hysterectomy; 7 phases, no frame-level tool labels). Request form on the
  project page; CC-BY-NC-SA 4.0, academic use only. Convert its annotations to per-video
  `<video>.csv` (`frame`, `phase`) and run `ml/scripts/prepare_generic.py`. EndoNet then trains
  without its tool head. The native annotation format has **not** been verified here.

Then run `run_pipeline.py --dataset cholec80|autolaparo` with pretrained weights (drop
`--no-pretrained`) and a realistic `--epochs`.

## Known differences from the EndoNet paper

- The temporal model is a **flat, constrained HMM**, not the paper's two-level hierarchical HMM.
- PyTorch/torchvision AlexNet instead of Caffe; hyperparameters are common defaults.
- `fc8` is the concatenation of fc7 and the tool confidences, feeding the phase layer.

## Reference

Twinanda et al., *EndoNet: A Deep Architecture for Recognition Tasks on Laparoscopic Videos*,
IEEE TMI 2017. arXiv:1602.03012.
