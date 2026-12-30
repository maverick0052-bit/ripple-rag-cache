"""The tests on local models. Usage: python local/run.py PHASE, in this order: large, small, judge, repair, groq, report.

One phase uses one model, so that a model stays loaded. Results go to local/*.jsonl and are never mixed with the Groq
results in stage1/ and stage2/. Large and small run in Ollama, the local judge in llama-server on JUDGE_URL. The phase
"groq" asks the Groq judge about the 55 local answers. The labels in labels.json and repair_labels.json are Claude's.
Costs are estimates: the local token counts at the Groq list prices of the models that the service uses.
The check prompt and the yes/no prompt were fixed before the first local call.
"""
import json, os, random, re, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "stage1"), str(ROOT / "stage2")]
from ripple import llm
from ripple.core import CACHE_THRESHOLD, Ripple, route
from ripple.prompts import NOT_IN_DOCS, answer_prompt, check_prompt, judge_prompt, parse_same, parse_verdict, same_prompt
from ripple.text import embedder
from compare import GRADES, grade_prompt, parse_grades

OLLAMA, JUDGE_URL = "http://127.0.0.1:11434/v1", os.environ.get("JUDGE_URL", "http://127.0.0.1:8011/v1")
GROQ_URL, GROQ_JUDGE = "https://api.groq.com/openai/v1", "qwen/qwen3.8-27b"
LARGE, SMALL, JUDGE = "llama3.1:8b", "llama3.2:3b", "qwen3.5-9b"
PRICE_OF = {LARGE: "openai/gpt-oss-120b", SMALL: "openai/gpt-oss-20b", JUDGE: "qwen/qwen3.8-27b"}
ONNX = str(ROOT / "model/onnx")
FLOOR = 0.7  # the yes/no check is asked for matches from here to CACHE_THRESHOLD. Set before the first local call


def rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def load(name):
    return {r["id"]: r for r in rows(HERE / f"{name}.jsonl")}


def call(name, id, model, prompt, max_tokens=1000, **extra):
    """One request, saved at once. A finished id is not asked again."""
    if id in load(name): return
    llm.BASE_URL = JUDGE_URL if model == JUDGE else OLLAMA
    r = llm.chat(model, prompt, max_tokens, effort=None)
    if r["finish"] == "length" or not r["text"]: print("cut short:", name, id)
    if r["tokens_in"] > 3000: print("long prompt, could be cut:", name, id, r["tokens_in"])
    if name in ("check", "judge", "judge_hand"): r["verdict"] = parse_verdict(r["text"])
    r.pop("limits"); r["cost_usd"] = llm.cost(PRICE_OF[model], r["tokens_in"], r["tokens_out"])
    with open(HERE / f"{name}.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"id": id, **extra, **r}) + "\n")


def ask_groq(name, id, prompt, **extra):
    """The Groq judge, used only for verdicts on the local answers. It waits for the limits. Usage: python local/run.py groq"""
    if id in load(name): return
    llm.BASE_URL = GROQ_URL
    r = llm.patient_chat(GROQ_JUDGE, prompt, 3000)  # with 900, one of the first 13 replies was cut short
    if r["finish"] == "length" or not r["text"]: raise RuntimeError(f"{name} {id}: reply was cut short")
    r["verdict"] = parse_verdict(r["text"])
    r.pop("limits")
    with open(HERE / f"{name}.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"id": id, **extra, **r}) + "\n")


def warm(model):
    """Load the model and the first tokens, so that no measured request includes the loading time."""
    llm.BASE_URL = JUDGE_URL if model == JUDGE else OLLAMA
    llm.chat(model, "Say yes.", 5, effort=None)


def stream():
    """40 requests: 24 different questions, 8 of them asked again word for word, 8 asked again in other words."""
    reworded = json.loads((ROOT / "stage2/reworded_pairs.json").read_text(encoding="utf-8"))
    rng = random.Random(4)
    first = rng.sample(sorted(reworded), 16)
    others = rng.sample(sorted({r["title"] for r in rows(ROOT / "stage1/written_questions.jsonl")} - set(reworded)), 8)
    new = [("new", q, q) for q in first + others]
    rng.shuffle(new)
    later = [("repeat", q, q) for q in first[:8]] + [("reworded", reworded[q], q) for q in first[8:]]
    rng.shuffle(later)
    return new + later


def questions():
    """The 32 different texts in the stream, with their passages from the January 2026 documentation."""
    path = HERE / "questions.json"
    if not path.exists():
        folder, db = ROOT / "model/docs-2026-01", ROOT / "model/local.db"
        db.unlink(missing_ok=True)
        r = Ripple(db, embedder(ONNX, 6))
        r.update({p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in sorted(folder.rglob("*.md"))})
        out = {}
        for _, q, _ in stream():
            t = time.perf_counter()
            with r.db() as con: passages, sims = r.top(con, r.vec(q))
            out[q] = dict(passages=passages, top=sims[0], search_s=time.perf_counter() - t)
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def pairs():
    from same import cases
    return cases()


def matches():
    """For each request in the stream: the closest earlier question and its similarity."""
    path = HERE / "matches.json"
    if not path.exists():
        texts = [q for _, q, _ in stream()]
        vecs, out = embedder(ONNX, 6)(texts), []
        for n, q in enumerate(texts):
            sims = vecs[:n] @ vecs[n]
            out.append([texts[int(sims.argmax())], float(sims.max())] if n else ["", 0.0])
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def replay(stream, close, search_s, answer, grade, pick, said=None, said_grade=None, said_s=None, cached=True):
    """What a policy does with the stream: one (route, seconds, cost, grade) for each request.

    answer[model][q]: seconds and cost. grade[q][model]. pick(q): the route. said[(saved, q)]: the yes/no check.
    said_grade[(saved, q)][model]: the grade of the saved answer for the new question.
    """
    out = []
    for (_, q, _), (saved, sim) in zip(stream, close):
        check_s, check_cost = 0, 0
        hit = cached and sim >= CACHE_THRESHOLD
        if cached and said is not None and not hit and sim >= FLOOR:
            check_s, check_cost = said_s[(saved, q)]
            hit = said[(saved, q)]
        if hit:
            g = grade[q][pick(q)] if saved == q else said_grade[(saved, q)][pick(saved)]
            out.append(("cache", search_s[q] + check_s, check_cost, g))
        else:
            s, usd = answer[pick(q)][q]
            out.append((pick(q), search_s[q] + check_s + s, check_cost + usd, grade[q][pick(q)]))
    return out


def summary(done):
    s, grades = [d[1] for d in done], [d[3] for d in done]
    return dict(requests=len(done), routes={k: sum(d[0] == k for d in done) for k in ("large", "small", "cache")},
                cost_usd=round(sum(d[2] for d in done), 6), p50_s=round(float(np.percentile(s, 50)), 2),
                p95_s=round(float(np.percentile(s, 95)), 2), **{g: grades.count(g) for g in GRADES},
                quality=round(sum(GRADES[g] for g in grades) / len(grades), 3))


def references():
    """Which of the 55 old answers are wrong now: {name: {id: bool}}.

    "claude" is the reference. The Groq judge reached its limit after cases 0 to 29, so "with_groq_judge" uses its
    verdict for those and Claude's label for the rest. The two show how much the result depends on the disagreements.
    """
    claude = {int(i): x["verdict"] == "now_wrong" for i, x in json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["labels"].items()}
    return {"claude": claude, "with_groq_judge": claude | {i: r["verdict"] == "now_wrong" for i, r in load("groq_judge").items()}}


def check_result(wrong, kept):
    """How the small-model check did against one reference. wrong: {id: bool}. kept: the ids that the check keeps."""
    from analyse import wilson
    bad, good = [i for i in wrong if wrong[i]], [i for i in wrong if not wrong[i]]
    found, removed = sum(i not in kept for i in bad), sum(i not in kept for i in good)
    return {"n": len(wrong), "wrong": len(bad), "wrong_95ci": wilson(len(bad), len(wrong)),
            "wrong_found": f"{found} of {len(bad)}", "wrong_found_95ci": wilson(found, len(bad)),
            "good_removed": f"{removed} of {len(good)}", "good_removed_95ci": wilson(removed, len(good))}


def grades_of(name):
    out, unclear = {}, 0
    for i, r in load(name).items():
        g = parse_grades(r["text"])
        unclear += not g
        g = g or {"A": "bad", "B": "bad"}  # an unclear reply counts against both models in the same way
        out[i] = {"large": g["B" if r["swap"] else "A"], "small": g["A" if r["swap"] else "B"]}
    return out, unclear


def report():
    from analyse import wilson
    cases = {c["id"]: c for c in rows(ROOT / "stage1/written_sample.jsonl")}
    old, judge, check = load("answers"), load("judge"), load("check")
    v = {i: r["verdict"] for i, r in judge.items()}
    kept = {i for i in check if check[i]["verdict"] in ("still_correct", "not_answerable")}
    count = lambda ids, d: {k: sum(d[i] == k for i in ids) for k in sorted({d[i] for i in ids})}
    hand = {int(i): x for i, x in json.loads((ROOT / "stage1/hand.json").read_text()).items()}
    jh, gj, refs = load("judge_hand"), {i: r["verdict"] for i, r in load("groq_judge").items()}, references()
    notes = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
    label = {int(i): x["verdict"] for i, x in notes["labels"].items()}
    before = {int(i) for i, x in notes["labels"].items() if x["already_wrong_before"]}
    bad = lambda d: {i for i in d if d[i] == "now_wrong"}
    wrong = {i for i, w in refs["claude"].items() if w}
    out = {"models": {"large": LARGE, "small": SMALL, "local_judge": JUDGE, "reference_judge": "Groq " + GROQ_JUDGE},
           "local_judge_on_28_labels": {"n": len(jh), "same_verdict": sum(jh[i]["verdict"] == hand[i] for i in jh),
                                        "good_answers_called_wrong": sum(jh[i]["verdict"] == "now_wrong" != hand[i] for i in jh),
                                        "different": [[i, hand[i], jh[i]["verdict"]] for i in jh if jh[i]["verdict"] != hand[i]]},
           "reference_on_55": {"verdicts_claude": count(label, label), "verdicts_local_judge": count(v, v),
                               "groq_judge": {"n": len(gj), "same_verdict": sum(label[i] == gj[i] for i in gj),
                                              "same_wrong_or_not": sum((label[i] == "now_wrong") == (gj[i] == "now_wrong") for i in gj),
                                              "judged_by_kind": count(gj, {i: cases[i]["kind"] for i in gj}),
                                              "different": [[i, cases[i]["q"], label[i], gj[i]] for i in gj if label[i] != gj[i]]},
                               "wrong": sorted(wrong), "of_these_already_wrong_before": sorted(wrong & before),
                               "made_wrong_by_the_change_95ci": [len(wrong - before), len(label), wilson(len(wrong - before), len(label))],
                               "by_kind": {k: [sum(refs["claude"][i] for i in g), len(g)] for k in sorted({c["kind"] for c in cases.values()})
                                           for g in [[i for i in label if cases[i]["kind"] == k]]},
                               "local_judge_wrong_and_wrong_in_reference": f"{len(bad(v) & wrong)} of {len(bad(v))}",
                               "refusals": sum(NOT_IN_DOCS in old[i]["text"] for i in old)},
           "check": {**{k: check_result(w, kept) for k, w in refs.items()}, "verdicts": count(check, {i: check[i]["verdict"] for i in check}),
                     "median_s": float(np.median([r["latency_s"] for r in check.values()])),
                     "mean_cost_usd": float(np.mean([r["cost_usd"] for r in check.values()])),
                     "mean_answer_cost_usd": float(np.mean([r["cost_usd"] for r in old.values()]))}}
    p, same = pairs(), load("same")
    embed = embedder(ONNX, 6)
    sims = (embed([r[0] for r in p]) * embed([r[1] for r in p])).sum(1)
    said, kind = np.array([parse_same(same[i]["text"], 1)[0] for i in range(len(p))]), np.array([r[2] for r in p])
    show = lambda hit: {k: f"{(hit & (kind == k)).sum()} of {(kind == k).sum()}" for k in ("yes", "reworded", "no")}
    out["cache_check"] = {"similarity_only": show(sims >= CACHE_THRESHOLD),
                          "with_check": {str(f): show((sims >= CACHE_THRESHOLD) | (said & (sims >= f))) for f in (.6, .7, .75, .8)},
                          "median_s": float(np.median([r["latency_s"] for r in same.values()])),
                          "mean_cost_usd": float(np.mean([r["cost_usd"] for r in same.values()]))}
    q = questions()
    answer = {m: {i: (r["latency_s"], r["cost_usd"]) for i, r in load(m).items()} for m in ("large", "small")}
    (grade, unclear), (crossed, unclear2) = grades_of("grades"), grades_of("stream_grades")
    ss = {tuple(json.loads(i)): r for i, r in load("stream_same").items()}
    pick = lambda x: route(x, q[x]["top"])
    base = (stream(), matches(), {x: c["search_s"] for x, c in q.items()}, answer, grade)
    said = {k: parse_same(r["text"], 1)[0] for k, r in ss.items()}
    args = dict(said=said, said_grade={tuple(json.loads(i)): g for i, g in crossed.items()}, said_s={k: (r["latency_s"], r["cost_usd"]) for k, r in ss.items()})
    runs = {"large model, no cache": replay(*base, lambda x: "large", cached=False), "small model, no cache": replay(*base, lambda x: "small", cached=False),
            "router, no cache": replay(*base, pick, cached=False), "router and cache": replay(*base, pick),
            "router, cache and yes/no check": replay(*base, pick, **args)}
    d = np.array([GRADES[a[3]] - GRADES[b[3]] for a, b in zip(runs["router and cache"], runs["large model, no cache"])])
    boot = np.random.default_rng(1).choice(d, (10000, len(d))).mean(1)
    out["comparison"] = {**{k: summary(r) for k, r in runs.items()}, "unclear_grades": unclear + unclear2,
                         "yes_no_calls": {f"{a} | {b}": x for (a, b), x in said.items()},
                         "quality_router_and_cache_minus_large": [float(x) for x in (d.mean(), *np.percentile(boot, [2.5, 97.5]))]}
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def phase(name):
    cases = {c["id"]: c for c in rows(ROOT / "stage1/written_sample.jsonl")}
    if name in ("large", "small"):
        model = LARGE if name == "large" else SMALL
        warm(model)
        for q, c in questions().items(): call(name, q, model, answer_prompt(q, c["passages"]), q=q)
    if name == "large":
        for i, c in cases.items(): call("answers", i, LARGE, answer_prompt(c["q"], c["before"]))
    if name == "small":
        old = load("answers")
        for i, c in cases.items(): call("check", i, SMALL, check_prompt(c["q"], old[i]["text"], c["after"]), 2000)
        for i, (a, b, _) in enumerate(pairs()): call("same", i, SMALL, same_prompt([(a, b)]))
        for (_, q, _), (saved, sim) in zip(stream(), matches()):
            if FLOOR <= sim < CACHE_THRESHOLD: call("stream_same", json.dumps([saved, q]), SMALL, same_prompt([(saved, q)]))
    if name == "judge":
        warm(JUDGE)
        first = {c["id"]: c for c in rows(ROOT / "stage1/sample.jsonl")}
        groq = {r["id"]: r for r in rows(ROOT / "stage1/answers.jsonl")}
        for i in json.loads((ROOT / "stage1/hand.json").read_text()):  # the same Groq answers that Claude labelled
            c = first[int(i)]
            call("judge_hand", int(i), JUDGE, judge_prompt(c["q"], groq[int(i)]["text"], c["after"]))
        old = load("answers")
        for i, c in cases.items(): call("judge", i, JUDGE, judge_prompt(c["q"], old[i]["text"], c["after"]))
        big, small = load("large"), load("small")
        for q, c in questions().items():
            swap = random.Random(q).random() < .5  # the judge does not know which model wrote which answer
            a, b = (small, big) if swap else (big, small)
            call("grades", q, JUDGE, grade_prompt(q, c["passages"], a[q]["text"], b[q]["text"]), swap=swap)
        crossed = [json.loads(i) for i, r in load("stream_same").items() if parse_same(r["text"], 1)[0]]
        crossed += [[s, q] for (_, q, _), (s, sim) in zip(stream(), matches()) if sim >= CACHE_THRESHOLD and s != q]
        for s, q in crossed:  # the saved answers to s, graded as answers to q
            call("stream_grades", json.dumps([s, q]), JUDGE, grade_prompt(q, questions()[q]["passages"], big[s]["text"], small[s]["text"]), swap=False)
    if name == "groq":
        old = load("answers")
        for i, c in cases.items(): ask_groq("groq_judge", i, judge_prompt(c["q"], old[i]["text"], c["after"]))
    if name == "repair":  # the cases that the local judge called wrong, written again by the model that the router picks
        embed, plan = embedder(ONNX, 6), []
        for i, r in load("judge").items():
            if r["verdict"] != "now_wrong": continue
            c = cases[i]
            plan.append((route(c["q"], float((embed([c["q"]]) @ embed([c["after"][0][1]]).T)[0, 0])), i))
        for r, i in sorted(plan): call("repair", i, LARGE if r == "large" else SMALL, answer_prompt(cases[i]["q"], cases[i]["after"]), route=r)


def main():
    t = time.time()
    report() if sys.argv[1] == "report" else phase(sys.argv[1])
    print(sys.argv[1], f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
