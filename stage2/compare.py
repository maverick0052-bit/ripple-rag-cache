"""Stage 2: the service against "large model, no cache" on 40 questions.

Usage: python stage2/compare.py run DOCS_FOLDER MODEL_DIR      (waits for limits, run it again to continue)
       python stage2/compare.py report
Both models answer every question once, so each route can be compared without more requests. The judge model
grades both answers in one request and does not know which model wrote which answer.
"""
import json, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from ripple import llm
from ripple.core import CACHE_THRESHOLD, Ripple, route
from ripple.prompts import NOT_IN_DOCS, answer_prompt, passages_text
from ripple.text import embedder

JUDGE = "qwen/qwen3.8-27b"
GRADES = {"good": 1.0, "partly": 0.5, "bad": 0.0}


def grade_prompt(question, passages, a, b):
    return f"""Grade two answers to one question. Use the documentation passages as the only source of truth.
good: correct according to the passages, and it answers the question.
partly: useful, but it misses an important step or has a small mistake.
bad: wrong, invented, or it does not answer. The answer "{NOT_IN_DOCS}" is good when the passages do not answer the question, and bad when they do.
Length and style do not matter. Two answers can have the same grade.

Question: {question}

Passages:
{passages_text(passages)}

Answer A: {a}

Answer B: {b}

Reply with exactly two lines:
A: good, partly or bad
B: good, partly or bad"""


def parse_grades(text):
    found = dict(re.findall(r"(?m)^\W*([AB])\W+(good|partly|bad)\b", text))
    return found if len(found) == 2 else None


def load(name):
    path = HERE / name
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}


def save(name, row):
    row.pop("limits", None)
    with open(HERE / name, "a", encoding="utf-8", newline="\n") as f:  # one thread writes each file
        f.write(json.dumps(row) + "\n")
    return row


def run(folder, model_dir):
    rows = (HERE.parent / "stage1/written_questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = random.Random(4).sample([json.loads(r)["title"] for r in rows], 40)
    db = Path(model_dir).parent / "compare.db"
    db.unlink(missing_ok=True)
    r = Ripple(db, embedder(model_dir, 6))
    r.update({p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in sorted(Path(folder).rglob("*.md"))})
    cases = []
    for i, q in enumerate(questions):
        start = time.perf_counter()
        with r.db() as con:
            passages, sims = r.top(con, r.vec(q))
        cases.append(dict(id=i, q=q, passages=passages, top=round(sims[0], 4), search_s=round(time.perf_counter() - start, 4)))
    done = {n: load(n) for n in ("large.jsonl", "small.jsonl", "grades.jsonl")}
    pools = [ThreadPoolExecutor(1) for _ in range(3)]

    def answer(name, model, c):
        reply = llm.patient_chat(model, answer_prompt(c["q"], c["passages"]), 1000)
        if reply["finish"] == "length" or not reply["text"]: raise RuntimeError(f"{name} {c['id']}: cut short")
        return save(name, dict(id=c["id"], q=c["q"], top=c["top"], search_s=c["search_s"], **reply))

    def grade(c, large, small):
        swap = random.Random(c["id"]).random() < .5
        a, b = (small, large) if swap else (large, small)
        reply = llm.patient_chat(JUDGE, grade_prompt(c["q"], c["passages"], a.result()["text"], b.result()["text"]), 900)
        g = parse_grades(reply["text"])
        if not g: raise RuntimeError(f"grade {c['id']}: unclear reply")
        save("grades.jsonl", dict(id=c["id"], large=g["B" if swap else "A"], small=g["A" if swap else "B"], raw=reply["text"]))

    jobs = []
    for c in cases:
        pair = []
        for pool, name, model in zip(pools, ("large.jsonl", "small.jsonl"), (llm.LARGE, llm.SMALL)):
            old = done[name].get(c["id"])
            pair.append(pool.submit(lambda n=name, m=model, c=c, old=old: old or answer(n, m, c)))
        jobs += pair
        if c["id"] not in done["grades.jsonl"]: jobs.append(pools[2].submit(grade, c, *pair))
    errors = {str(j.exception())[:200] for j in jobs if j.exception()}
    print({n: len(load(n)) for n in done})
    if errors: sys.exit("Run the same command again. " + " | ".join(errors))


def summary(rows, grades):
    """rows: (question id, "large" | "small" | "cache", latency, cost) for each request."""
    latency = [r[2] for r in rows]
    return dict(requests=len(rows), cost_usd=round(sum(r[3] for r in rows), 6), p50_s=round(float(np.percentile(latency, 50)), 2),
                p95_s=round(float(np.percentile(latency, 95)), 2), good=sum(g == "good" for g in grades),
                partly=sum(g == "partly" for g in grades), bad=sum(g == "bad" for g in grades),
                quality=round(sum(GRADES[g] for g in grades) / len(grades), 3))


def report():
    answers, grades = {"large": load("large.jsonl"), "small": load("small.jsonl")}, load("grades.jsonl")
    ids = sorted(grades)

    def policy(choose, repeats=0):
        rows, got = [], []
        for i in ids + random.Random(5).sample(ids, repeats):
            m = "cache" if any(r[0] == i for r in rows) and repeats else choose(answers["large"][i])
            if m == "cache":  # the first answer to the same question, found by the same search
                first = next(r for r in rows if r[0] == i)
                rows.append((i, "cache", answers["large"][i]["search_s"], 0)); got.append(grades[i][first[1]])
            else:
                a = answers[m][i]
                rows.append((i, m, a["search_s"] + a["latency_s"], a["cost_usd"])); got.append(grades[i][m])
        return {**summary(rows, got), "routes": {k: sum(r[1] == k for r in rows) for k in ("small", "large", "cache")}}

    def routed(a): return route(a["q"], a["top"])
    out = {"questions": len(ids), "large_only": policy(lambda a: "large"), "small_only": policy(lambda a: "small"),
           "router": policy(routed),
           "large_only_with_20_repeats_no_cache": None, "router_and_cache_with_20_repeats": policy(routed, 20)}
    again = random.Random(5).sample(ids, 20)
    big = answers["large"]
    out["large_only_with_20_repeats_no_cache"] = summary(
        [(i, "large", big[i]["search_s"] + big[i]["latency_s"], big[i]["cost_usd"]) for i in ids + again],
        [grades[i]["large"] for i in ids + again])
    # uncertainty of the quality difference, router minus large only
    d = np.array([GRADES[grades[i][routed(big[i])]] - GRADES[grades[i]["large"]] for i in ids])
    boot = np.random.default_rng(1).choice(d, (10000, len(d))).mean(1)
    out["quality_difference_95ci"] = [round(float(d.mean()), 3), *(round(float(x), 3) for x in np.percentile(boot, [2.5, 97.5]))]
    (HERE / "compare.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    run(*sys.argv[2:]) if sys.argv[1] == "run" else report()
