"""Stage 3: compare cache refresh policies on the replay of the documentation history.

Usage: python stage3/policies.py stage3/events
The event counts are exact: they come from the replay of the 92 written questions. The share of wrong answers
and the quality of the small-model check come from the 55 cases in local/, so every "wrong" and "good" number is an
ESTIMATE that is scaled up from that sample. Claude's labels say which cases are wrong. "with_groq_judge" uses the
verdict of the Groq judge for the 30 cases that it reached. "made_wrong_by_the_change" counts only the answers that were
good before the change.
"""
import json, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).parent
STAGE1 = HERE.parent / "stage1"
sys.path[:0] = [str(HERE.parent), str(STAGE1), str(HERE.parent / "local")]
from analyse import load
from run import references

A1, A2, B, C = "a1_new_text_page_unchanged", "a2_new_text_page_changed", "b_page_changed_same_top5", "c_passage_changed"
KINDS = (A1, A2, B, C)


def compare(count, real, wrong, found, false_alarm, answer_months, cost_answer, cost_check):
    """count / real: events per kind, all / with changed words. wrong: share of wrong answers in the real ones.
    found: share of wrong answers that the check does not keep. false_alarm: share of good answers that it removes."""
    total_wrong = sum(real[k] * wrong[k] for k in KINDS)

    def row(removed, wrong_removed, checks=0):
        return dict(removed=round(removed), wrong_answers_left=round(total_wrong - wrong_removed, 1),
                    good_answers_removed=round(removed - wrong_removed),
                    cost_usd=round(removed * cost_answer + checks * cost_check, 4), checks=round(checks))
    w = {k: real[k] * wrong[k] for k in KINDS}
    checks = sum(real[k] for k in (A1, A2, C))
    reached_wrong = w[A1] + w[A2] + w[C]
    return {
        "no refresh": row(0, 0),
        "delete all, every month": row(answer_months, total_wrong),
        "delete all, every 3 months": row(answer_months / 3, total_wrong / 3),
        "delete by source page": row(count[A2] + count[B] + count[C], w[A2] + w[B] + w[C]),
        "delete by used passage": row(count[C], w[C]),
        "delete by reach only (similarity)": row(count[A1] + count[A2] + count[C], reached_wrong),
        "Ripple (reach, then check)": row(reached_wrong * found + (checks - reached_wrong) * false_alarm, reached_wrong * found, checks),
        "estimated_wrong_events": round(total_wrong, 1)}


def main(folder):
    rows = map(json.loads, (STAGE1 / "written_questions.jsonl").read_text(encoding="utf-8").splitlines())
    start = {r["title"]: r["start"] for r in rows}
    events = [e for p in sorted(Path(folder).glob("written_questions_events_*.json"))
              for e in json.loads(p.read_text(encoding="utf-8"))["events"] if e["date"] > start[e["q"]]]
    months = sum((2026 - int(s[:4])) * 12 + 1 - int(s[5:7]) for s in start.values())
    count, real = Counter(e["kind"] for e in events), Counter(e["kind"] for e in events if e["real_change"])
    cases = load("written_sample.jsonl")
    answers, check = (load(f"../local/{n}.jsonl") for n in ("answers", "check"))
    kept = {i for i in check if check[i]["verdict"] in ("still_correct", "not_answerable")}
    mean = lambda d: sum(r["cost_usd"] for r in d.values()) / len(d)

    def result(truth):
        bad, good = [i for i in truth if truth[i]], [i for i in truth if not truth[i]]
        wrong = {B: 0.0}  # assumed, not measured: identical passages give no reason to change the answer
        for k in (A1, A2, C):
            group = [i for i in truth if cases[i]["kind"] == k]
            wrong[k] = sum(truth[i] for i in group) / len(group)
        found = sum(i not in kept for i in bad) / len(bad)
        false_alarm = sum(i not in kept for i in good) / len(good)
        return {"judged_cases": len(truth), "wrong_in_sample": len(bad), "wrong_share": wrong, "check_finds_wrong": round(found, 3),
                "check_removes_good": round(false_alarm, 3),
                "policies": compare(count, real, wrong, found, false_alarm, months, mean(answers), mean(check))}
    refs = references()
    labels = json.loads((HERE.parent / "local/labels.json").read_text(encoding="utf-8"))["labels"]
    changed = {i: w and not labels[str(i)]["already_wrong_before"] for i, w in refs["claude"].items()}
    out = {"answer_months": months, "events": dict(count), "events_with_changed_words": dict(real), **result(refs["claude"]),
           "with_groq_judge": result(refs["with_groq_judge"]),
           "made_wrong_by_the_change": result(changed)}
    (HERE / "policies.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
