"""Stage 1b, step 3: count the verdicts. Usage: python stage1/analyse.py [written_]"""
import json, sys
from collections import Counter
from math import sqrt
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from ripple.prompts import NOT_IN_DOCS


def wilson(k, n, z=1.96):
    """95% interval for a share. It stays honest for small samples and for 0 of n."""
    if not n: return [0, 1]
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, mid - half), 3), round(min(1, mid + half), 3)]


def load(name):
    path = HERE / name
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}


def main(tag=""):
    cases, answers, judge, check = (load(tag + n + ".jsonl") for n in ("sample", "answers", "judge", "check"))
    refused = {i for i, a in answers.items() if NOT_IN_DOCS in a["text"]}
    groups = {"all": list(judge)} | {k: [i for i in judge if cases[i]["kind"] == k] for k in sorted({c["kind"] for c in cases.values()})}
    out = {"judged": len(judge), "of": len(cases), "old_answers_that_were_refusals": len(refused), "groups": {}}
    for name, ids in groups.items():
        wrong = [i for i in ids if judge[i]["verdict"] == "now_wrong"]
        real = [i for i in ids if i not in refused]
        out["groups"][name] = {
            "n": len(ids), "verdicts": dict(Counter(judge[i]["verdict"] for i in ids)),
            "now_wrong_95ci": wilson(len(wrong), len(ids)),
            "wrong_of_correct_or_wrong": [len(wrong), decided := sum(judge[i]["verdict"] in ("now_wrong", "still_correct") for i in ids), wilson(len(wrong), decided)], "refusals": len(ids) - len(real),
            "wrong_refusals": sum(i in refused for i in wrong),
            "real_answers_wrong": f"{sum(i not in refused for i in wrong)} of {len(real)}"}
    both = [i for i in judge if i in check]
    pair = Counter((judge[i]["verdict"] == "now_wrong", check[i]["verdict"]) for i in both)
    out["small_model_check"] = {"n": len(both), **{("judge_wrong" if w else "judge_not_wrong") + "/check_" + v: c for (w, v), c in sorted(pair.items())}}
    if not tag:
        hand = {int(k): v for k, v in json.loads((HERE / "hand.json").read_text()).items()}
        ids = [i for i in hand if i in judge]
        out["hand_check_by_claude"] = {
            "n": len(ids), "same_verdict": sum(hand[i] == judge[i]["verdict"] for i in ids),
            "same_wrong_or_not": sum((hand[i] == "now_wrong") == (judge[i]["verdict"] == "now_wrong") for i in ids),
            "different": [[i, hand[i], judge[i]["verdict"]] for i in ids if hand[i] != judge[i]["verdict"]]}
    out["mean_cost_usd"] = {n: round(sum(r["cost_usd"] for r in d.values()) / len(d), 7) for n, d in (("answer_large", answers), ("check_small", check)) if d}
    (HERE / f"{tag}verdicts.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
