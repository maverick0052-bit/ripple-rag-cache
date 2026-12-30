"""Stage 1b, step 2: write the old answer from the old passages, then compare it with the new passages.

Usage: python stage1/judge.py [written_ [nocheck]]      It waits for limits. If it stops, run it again to continue.
Large model: answer. Judge model: reference verdict. Small model: the check that Ripple would do.
Each result is saved at once in answers.jsonl, judge.jsonl or check.jsonl. "written_" is the second sample.
check.jsonl of the first sample was made with judge_prompt and low effort, before check_prompt was improved on it.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from ripple import llm
from ripple.core import CHECK_EFFORT
from ripple.prompts import answer_prompt, check_prompt, judge_prompt, parse_verdict

HERE = Path(__file__).parent
JUDGE = "qwen/qwen3.8-27b"
SET = sys.argv[1] if len(sys.argv) > 1 else ""


def load(name):
    path = HERE / (SET + name)
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else {}


def ask(name, id, model, prompt, max_tokens):
    effort = CHECK_EFFORT if name == "check.jsonl" else "low"
    r = {"id": id, **llm.patient_chat(model, prompt, max_tokens, effort)}
    r.pop("limits")
    if r["finish"] == "length" or not r["text"]:
        raise RuntimeError(f"{name} {id}: reply was cut short")
    if name != "answers.jsonl":
        r["verdict"] = parse_verdict(r["text"])
    with open(HERE / (SET + name), "a", encoding="utf-8", newline="\n") as f:  # one thread writes each file
        f.write(json.dumps(r) + "\n")
    return r


def main():
    cases = list(load("sample.jsonl").values())
    done = {n: load(n) for n in ("answers.jsonl", "judge.jsonl", "check.jsonl")}
    answers, judging, checking = (ThreadPoolExecutor(1) for _ in range(3))  # one thread for each model

    def compare(name, model, case, answer, prompt):
        text = answer.result()["text"]
        return ask(name, case["id"], model, prompt(case["q"], text, case["after"]), 900)

    jobs = []
    for c in cases:
        i = c["id"]
        old = done["answers.jsonl"].get(i)
        a = answers.submit(lambda c=c, old=old: old or ask(
            "answers.jsonl", c["id"], llm.LARGE, answer_prompt(c["q"], c["before"]), 1000))
        jobs.append(a)
        if i not in done["judge.jsonl"]: jobs.append(judging.submit(compare, "judge.jsonl", JUDGE, c, a, judge_prompt))
        if i not in done["check.jsonl"] and "nocheck" not in sys.argv: jobs.append(checking.submit(compare, "check.jsonl", llm.SMALL, c, a, check_prompt))
    errors = {str(j.exception())[:300] for j in jobs if j.exception()}
    print({n: len(load(n)) for n in done}, "of", len(cases))
    if errors: sys.exit("Run the same command again later. " + " | ".join(sorted(errors)[:5]))


if __name__ == "__main__":
    main()
