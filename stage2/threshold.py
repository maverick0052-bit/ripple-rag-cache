"""Stage 2, threshold study, step 2: how often would a cache hit be right at each threshold?

LABELS were made by Claude from the two titles only, not by a human, before any threshold was chosen.
YES: one documentation answer serves both questions. UNCLEAR: a title is too vague to tell. The rest are NO.
"""
import json
from pathlib import Path
HERE = Path(__file__).parent
YES = {23, 28, 29, 57, 61, 63, 68, 69, 80, 82, 84, 87, 88, 90, 91, 97, 99, 101, 103, 104, 105, 107, 108, 114}
UNCLEAR = {37, 40, 42, 48, 50, 64, 66, 71, 79, 94, 95, 98, 100, 106, 110, 111, 115}

pairs = [json.loads(l) for l in (HERE / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
bands = json.loads((HERE / "bands.json").read_text(encoding="utf-8"))
out = {"by_band": [], "by_threshold": []}
for b in bands:
    ids = [p["id"] for p in pairs if p["band"] == b["from"]]
    out["by_band"].append({**b, "labelled": len(ids), "yes": len(YES & set(ids)), "unclear": len(UNCLEAR & set(ids))})
for t in (.6, .65, .7, .75, .8, .85, .9, .95):  # weight each band by its real number of pairs
    good = maybe = total = 0
    for b, r in zip(bands, out["by_band"]):
        ids = [p["id"] for p in pairs if p["band"] == b["from"] and p["sim"] >= t]
        w = b["pairs"] / r["labelled"]
        total += w * len(ids); good += w * len(YES & set(ids)); maybe += w * len(UNCLEAR & set(ids))
    out["by_threshold"].append({"threshold": t, "pairs_that_hit": round(total), "right": round(good / total, 2),
                                "right_or_unclear": round((good + maybe) / total, 2)})
(HERE / "threshold.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for part in out.values():
    for row in part: print(row)
