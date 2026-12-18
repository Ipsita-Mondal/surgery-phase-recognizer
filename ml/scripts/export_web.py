"""Copy a pipeline report into the web app's data folder after sanity-checking its shape."""
import argparse
import json
import os

p = argparse.ArgumentParser()
p.add_argument("--report", required=True)
p.add_argument("--out", default="../web/public/data/report.json")
a = p.parse_args()
r = json.load(open(a.report))
for key in ("meta", "phases", "tools", "models", "videos"):
    assert key in r, f"report missing '{key}'"
for v, e in r["videos"].items():
    n = len(e["labels"])
    assert all(len(p) == n for p in e["preds"].values()), f"length mismatch in {v}"
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(r, open(a.out, "w"), separators=(",", ":"))
print("exported", len(r["videos"]), "videos ->", a.out)
