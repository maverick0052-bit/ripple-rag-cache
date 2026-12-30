"""The last three tests, on Groq. Usage: python stage4/run.py check | same | quality | report

THE RULES. Written and committed before the first request of these tests. No prompt or setting changes afterwards.

1. check: the check of the service (small model, check_prompt, CHECK_EFFORT) on the 55 old answers in local/answers.jsonl,
   in random order. A local 8B model wrote these answers. The reference is Claude's labels: 8 wrong, 47 good.
   The service keeps the check on only if it finds at least 7 of the 8 wrong answers AND keeps at least 24 of the 47
   good ones. If not, the default becomes "delete every affected answer", and the check is an experimental setting.
2. same: the yes/no question of same_prompt, one pair in each request, for pairs with a similarity from FLOOR (0.70) to
   0.95. Pairs: the 20 rewordings and the 75 "other question" pairs of stage 2, mixed in random order. A rewording
   outside the band cannot be caught, so it counts as missed and needs no request.
   The service gets the question only if it gives at most 1 wrong hit AND catches at least 8 of the 20 rewordings, with
   at least 20 "other question" pairs asked. If not, or if the limit ends the test first, the 0.95 threshold stays.
3. quality: for each different question of the 40-request test where "router and cache" and "large model, no cache" gave
   different answers, the judge (qwen3.8-27b) sees both in random order without names. It says which one is better, or
   equal. The result is wins, losses and ties. "No clear difference" (two-sided sign test, p >= 0.05) does not prove
   equal quality, so no result of this test permits the words "maintaining quality".

A test stops early when its rule cannot be met any more, because the requests are few and test 2 needs them. A test
also stops at the daily limit. Then the finished random part is the result, with its size. The report has three
states: "met", "cannot be met" and "not finished". An early stop makes the rates biased, so a test that stopped
early gets counts only and no interval.
"""
import json, math, random, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "local"), str(ROOT / "stage1"), str(ROOT / "stage2")]
from ripple import llm
from ripple.core import CACHE_THRESHOLD, CHECK_EFFORT, route
from ripple.prompts import NOT_IN_DOCS, check_prompt, parse_same, parse_verdict, passages_text, same_prompt
import run as local
from analyse import wilson

FLOOR = local.FLOOR


def load(name):
    return {r["id"]: r for r in local.rows(HERE / f"{name}.jsonl")}


def ask(name, id, model, prompt, max_tokens, effort="low"):
    r = llm.chat(model, prompt, max_tokens, effort)
    r.pop("limits")
    with open(HERE / f"{name}.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"id": id, **r}) + "\n")


def shuffled(items, seed):
    items = list(items)
    random.Random(seed).shuffle(items)
    return items


# 1. The check of saved answers

def check_counts():
    """The four counts, with the same rule as Ripple.check_pending for what is kept."""
    wrong, old, n = local.references()["claude"], local.load("answers"), dict(found=0, missed=0, kept=0, removed=0)
    for i, r in load("check").items():
        v = parse_verdict(r["text"])
        keep = v == "still_correct" or (v == "not_answerable" and NOT_IN_DOCS in old[i]["text"])
        n[("missed" if keep else "found") if wrong[i] else ("kept" if keep else "removed")] += 1
    return n


def check():
    cases, old = {c["id"]: c for c in local.rows(ROOT / "stage1/written_sample.jsonl")}, local.load("answers")
    for i in shuffled(sorted(cases), 11):
        n = check_counts()
        if n["missed"] > 1 or n["removed"] > 23: return print("The rule cannot be met any more:", n)
        if i not in load("check"):
            ask("check", i, llm.SMALL, check_prompt(cases[i]["q"], old[i]["text"], cases[i]["after"]), 2000, CHECK_EFFORT)


# 2. Reworded questions

def pairs():
    """(id, saved question, new question, kind) for the pairs in the band, in random order. Kinds: reworded, no."""
    p = [(i, a, b, k) for i, (a, b, k) in enumerate(local.pairs()) if k != "yes"]
    path = HERE / "similarity.json"
    if not path.exists():
        embed = local.embedder(local.ONNX, 6)
        sims = (embed([x[1] for x in p]) * embed([x[2] for x in p])).sum(1)
        path.write_text(json.dumps({x[0]: round(float(s), 4) for x, s in zip(p, sims)}, indent=1), encoding="utf-8")
    sims = json.loads(path.read_text(encoding="utf-8"))
    return shuffled([x for x in p if FLOOR <= sims[str(x[0])] < CACHE_THRESHOLD], 12)


def same_counts():
    done, n = load("same"), dict(caught=0, not_caught=0, wrong_hits=0, right_misses=0)
    for i, _, _, kind in pairs():
        if i in done:
            yes = parse_same(done[i]["text"], 1)[0]
            n[("caught" if yes else "not_caught") if kind == "reworded" else ("wrong_hits" if yes else "right_misses")] += 1
    return n


def same():
    in_band = sum(p[3] == "reworded" for p in pairs())
    for i, a, b, _ in pairs():
        n = same_counts()
        if n["wrong_hits"] > 1 or in_band - n["not_caught"] < 8: return print("The rule cannot be met any more:", n)
        if i not in load("same"): ask("same", i, llm.SMALL, same_prompt([(a, b)]), 900)


# 3. The quality of the answers

def quality_prompt(question, passages, first, second):
    return f"""Two assistants answered the same question from the same documentation passages.
Which answer helps the person more? A good answer is correct, agrees with the passages and answers the question.
Do not prefer an answer because it is longer.

Question: {question}

Passages:
{passages_text(passages)}

First answer: {first}

Second answer: {second}

Reply with one of these on the first line: first better / second better / equal. Give one short reason on the second line."""


def parse_better(text):
    found = re.search(r"\b(first|second)\W+better\b|\bequal\b", text.lower())
    return (found.group(1) or "equal") if found else None


def quality_plan():
    """The questions with two different answers. "router and cache" uses the small model's answer for these."""
    q, big, small = local.questions(), local.load("large"), local.load("small")
    return shuffled(sorted(x for x in q if route(x, q[x]["top"]) == "small" and big[x]["text"] != small[x]["text"]), 13)


def router_first(question):
    return quality_plan().index(question) % 2 == 0  # each answer is first in half of the questions


def quality():
    q, big, small = local.questions(), local.load("large"), local.load("small")
    for x in quality_plan():
        if x not in load("quality"):
            two = (small, big) if router_first(x) else (big, small)
            ask("quality", x, local.GROQ_JUDGE, quality_prompt(x, q[x]["passages"], *(m[x]["text"] for m in two)), 3000)


def quality_counts():
    n = dict(router_better=0, large_better=0, equal=0, unclear=0)
    for x, r in load("quality").items():
        said = parse_better(r["text"])
        n["unclear" if said is None else "equal" if said == "equal" else
          "router_better" if (said == "first") == router_first(x) else "large_better"] += 1
    return n


def sign_test(a, b):
    """Two-sided p value for a wins and b losses, without the ties."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(max(a, b), n + 1)) / 2 ** n) if n else 1.0


def report():
    c, s, w = check_counts(), same_counts(), quality_counts()
    rate = lambda k, n: {"count": f"{k} of {n}", "95ci": wilson(k, n) if n else None}
    in_band = {k: sum(p[3] == k for p in pairs()) for k in ("reworded", "no")}

    def part(name, total, met, impossible, **rates):
        r = load(name).values()
        rule = "met" if met else "cannot be met" if impossible else "not finished"
        early = rule == "cannot be met" and len(r) < total
        return {"rule": rule, "asked": f"{len(r)} of {total}", **{k: rate(*v)["count"] if early else rate(*v) for k, v in rates.items()},
                **({"median_s": float(np.median([x["latency_s"] for x in r])), "mean_cost_usd": float(np.mean([x["cost_usd"] for x in r]))} if r else {})}

    others, judged = s["wrong_hits"] + s["right_misses"], load("quality").values()
    out = {"check": part("check", 55, c["found"] >= 7 and c["kept"] >= 24, c["missed"] > 1 or c["removed"] > 23,
                         wrong_found=(c["found"], c["found"] + c["missed"]), good_kept=(c["kept"], c["kept"] + c["removed"])),
           "same": {"in_band": in_band, **part("same", sum(in_band.values()),
                    s["wrong_hits"] <= 1 and s["caught"] >= 8 and others >= 20 and len(load("same")) == sum(in_band.values()),
                    s["wrong_hits"] > 1 or in_band["reworded"] - s["not_caught"] < 8,
                    rewordings_caught=(s["caught"], s["caught"] + s["not_caught"]), wrong_hits=(s["wrong_hits"], others))},
           "quality": {"asked": f"{len(judged)} of {len(quality_plan())}", "all_questions": len(local.questions()), **w,
                       "judge_chose_the_first_answer": sum(parse_better(r["text"]) == "first" for r in judged),
                       "sign_test_p": round(sign_test(w["router_better"], w["large_better"]), 3)}}
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    try:
        {"check": check, "same": same, "quality": quality, "report": report}[sys.argv[1]]()
    except llm.LimitReached as e:
        print("Stopped:", e)
