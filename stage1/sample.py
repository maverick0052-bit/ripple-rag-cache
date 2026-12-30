"""Stage 1b, step 1: draw the fixed random sample. Run it once, before any model call.

Usage: python stage1/sample.py EVENTS_DIR [written_]
"written_" is the second sample: questions that the documentation could answer on their start date, and only
changes to the words, because Ripple keeps an answer without a check when only the markup changed.
"""
import json, random, sys
from collections import Counter
from pathlib import Path

SIZES = {"a1_new_text_page_unchanged": 25, "a2_new_text_page_changed": 25,
         "b_page_changed_same_top5": 10, "c_passage_changed": 25}
WRITTEN_SIZES = {"a1_new_text_page_unchanged": 20, "a2_new_text_page_changed": 20, "c_passage_changed": 20}
HERE = Path(__file__).parent


def draw(events, sizes, seed=1):
    """A random sample per kind, with each question used at most once in the whole sample."""
    events = sorted(events, key=lambda e: (e["date"], e["q"]))
    random.Random(seed).shuffle(events)
    used, out = set(), []
    for kind, size in sizes.items():
        n = 0
        for e in events:
            if n < size and e["kind"] == kind and e["q"] not in used:
                used.add(e["q"]); out.append(e); n += 1
    return out


def main(folder, tag=""):
    events, passages = [], {}
    for path in sorted(Path(folder).glob(f"{tag}*events_*.json" if tag else "events_*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        events += d["events"]; passages.update(d["passages"])
    sizes = SIZES
    if tag:
        rows = map(json.loads, (HERE / "written_questions.jsonl").read_text(encoding="utf-8").splitlines())
        start = {r["title"]: r["start"] for r in rows}
        events = [e for e in events if e["date"] > start[e["q"]]]
        sizes = WRITTEN_SIZES
    population = {"events": dict(Counter(e["kind"] for e in events)),
                  "events_with_a_real_change": dict(Counter(e["kind"] for e in events if e["real_change"]))}
    (HERE / f"{tag}population.json").write_text(json.dumps(population, indent=1), encoding="utf-8")
    print(json.dumps(population, indent=1))
    if (HERE / f"{tag}sample.jsonl").exists():
        sys.exit("The sample is already drawn. It stays as it is, only the counts are new.")
    if tag:
        events = [e for e in events if e["real_change"]]
    with open(HERE / f"{tag}sample.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for i, e in enumerate(draw(events, sizes)):
            for side in ("before", "after"):
                e[side] = [passages[k] for k, _ in e[side]]
            f.write(json.dumps({"id": i, **e}) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
