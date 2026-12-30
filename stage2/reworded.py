"""Stage 2, threshold study, step 3: do reworded questions hit the cache, and do different questions hit it wrongly?

Usage: python stage2/reworded.py MODEL_DIR
The rewordings were written by Claude before the similarities were known.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from ripple.text import embedder

REWORDED = json.loads((HERE / "reworded_pairs.json").read_text(encoding="utf-8"))
rows = (HERE.parent / "stage1/written_questions.jsonl").read_text(encoding="utf-8").splitlines()
questions = [json.loads(r)["title"] for r in rows]
assert set(REWORDED) <= set(questions)
embed = embedder(sys.argv[1], 6)
S = embed(list(REWORDED.values())) @ embed(questions).T
D = embed(questions) @ embed(questions).T
np.fill_diagonal(D, 0)
own = np.array([questions.index(q) for q in REWORDED])
out = {"reworded": len(own), "different_questions": len(questions), "by_threshold": []}
for t in (.95, .9, .85, .8, .75, .7):
    hit, right = S.max(1) >= t, S.argmax(1) == own
    out["by_threshold"].append({"threshold": t, "right_hits": int((hit & right).sum()), "wrong_hits": int((hit & ~right).sum()),
                                "different_questions_that_hit_another": int((D.max(1) >= t).sum())})
(HERE / "reworded.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for row in out["by_threshold"]: print(row)
i, j = divmod(int(D.argmax()), len(questions)); print("closest different pair:", round(float(D.max()), 3), questions[i], "||", questions[j])
