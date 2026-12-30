"""Stage 2, threshold study, step 5: can the small model decide if two questions need the same answer?

Usage: python stage2/same.py run | report MODEL_DIR
119 pairs (24 yes, 75 no, 20 reworded), 10 in each request to save the daily limit. Then 6 single pairs, which is
how the service would ask, for the real cost and latency. The prompt was fixed before the first call.
"""
import json, random, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from ripple import llm
from ripple.prompts import parse_same, same_prompt

pairs = [json.loads(l) for l in (HERE / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
FILE = HERE / "same.jsonl"


def cases():
    from threshold import UNCLEAR, YES
    rows = [(p["a"], p["b"], "yes" if p["id"] in YES else "no") for p in pairs if p["id"] not in UNCLEAR]
    rows += [(a, b, "reworded") for a, b in json.loads((HERE / "reworded_pairs.json").read_text(encoding="utf-8")).items()]
    random.Random(7).shuffle(rows)
    return rows


def main():
    rows = cases()
    batches = [rows[i:i + 10] for i in range(0, len(rows), 10)] + [[r] for r in rows[:6]]
    done = [json.loads(l) for l in FILE.read_text(encoding="utf-8").splitlines()] if FILE.exists() else []
    if sys.argv[1] == "run":
        for batch in batches[len(done):]:
            r = llm.patient_chat(llm.SMALL, same_prompt([b[:2] for b in batch]), 900)
            r.pop("limits")
            with open(FILE, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps({"same": parse_same(r["text"], len(batch)), **r}) + "\n")
        return
    from ripple.text import embedder
    embed = embedder(sys.argv[2], 6)
    sims = (embed([r[0] for r in rows]) * embed([r[1] for r in rows])).sum(1)
    n = len(batches) - 6
    said = np.array([x for d in done[:n] for x in d["same"]])
    kind = np.array([r[2] for r in rows])
    out = {"by_floor": []}
    for floor in (.6, .7, .75, .8):
        hit = (sims >= .95) | (said & (sims >= floor))
        out["by_floor"].append({"floor": floor, **{k: f"{(hit & (kind == k)).sum()} of {(kind == k).sum()}" for k in ("yes", "reworded", "no")}})
    out["wrong_hits"] = [[round(float(s), 3), *r[:2]] for s, r, x in zip(sims, rows, said) if x and r[2] == "no"]
    single = done[n:]
    out["single_call"] = {"n": len(single), "mean_cost_usd": round(float(np.mean([d["cost_usd"] for d in single])), 7),
                          "median_latency_s": float(np.median([d["latency_s"] for d in single])),
                          "same_as_batch": sum(d["same"][0] == bool(x) for d, x in zip(single, said))}
    (HERE / "same.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
