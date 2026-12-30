"""Stage 2, threshold study, step 1: draw question pairs from each similarity band, for labelling.

Usage: python stage2/pairs.py MODEL_DIR
"""
import json, random, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "stage1"))
from reach import embedder

BANDS = [(.6, .65), (.65, .7), (.7, .75), (.75, .8), (.8, .85), (.85, 1.01)]
rows = (HERE.parent / "stage1/questions.jsonl").read_text(encoding="utf-8").splitlines()
questions = list(dict.fromkeys(json.loads(r)["title"] for r in rows))
Q = embedder(sys.argv[1])(questions)
S = np.triu(Q @ Q.T, 1)
rng, out, count = random.Random(1), [], []
for lo, hi in BANDS:
    band = list(zip(*np.where((S >= lo) & (S < hi))))
    count.append({"from": lo, "pairs": len(band)})
    for i, j in rng.sample(band, min(20, len(band))):
        out.append({"id": len(out), "band": lo, "sim": round(float(S[i, j]), 3), "a": questions[i], "b": questions[j]})
(HERE / "pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in out), encoding="utf-8")
(HERE / "bands.json").write_text(json.dumps(count), encoding="utf-8")
for p in out: print(p["id"], p["a"], "||", p["b"])
