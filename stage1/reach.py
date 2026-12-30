"""Stage 1a: when documentation changes, which already-answered questions does the change reach?

Usage: python stage1/reach.py REPO MODEL_DIR YEAR... [QUESTIONS.jsonl]
Replays the real docs month by month. "Missed" means new text enters a question's top 5, but nothing the
old answer used has changed, so a delete-by-source cache keeps the old answer. This is an upper bound on
wrong answers: it does not prove that the answer is wrong.
"""
import hashlib, json, re, subprocess, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent))
from ripple.text import chunk, embedder, plain

K = 5
SKIP = {"release-notes.md", "fastapi-people.md", "external-links.md", "contributing.md", "newsletter.md"}


def classify(before, after, old_texts, changed_pages):
    """before/after: top-K (page, text) pairs in two snapshots. Returns three booleans:
    page_changed  - a page the answer used was edited or removed (delete-by-page fires)
    chunk_changed - a passage the answer used no longer exists word for word (delete-by-passage fires)
    new_text      - a passage that did not exist before is now in the top K
    """
    texts_now = old_texts[1]
    return (any(p in changed_pages for p, _ in before),
            any(t not in texts_now for _, t in before),
            any(t not in old_texts[0] for _, t in after))


def stratum(page, passage, new, same):
    """The kind of event, or None when nothing reached the question."""
    if passage: return "c_passage_changed"
    if new: return "a2_new_text_page_changed" if page else "a1_new_text_page_unchanged"
    if page: return "b_page_changed_same_top5" if same else "other"


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, encoding="utf-8").stdout


def snapshot(repo, date, blobs={}):
    commit = git(repo, "rev-list", "-1", f"--before={date}T00:00:00Z", "HEAD").strip()
    pages, chunks = {}, []
    for line in git(repo, "ls-tree", "-r", commit, "docs/en/docs").splitlines():
        meta, path = line.split("\t")
        sha = meta.split()[2]
        if path.endswith(".md") and Path(path).name not in SKIP:
            if sha not in blobs:
                blobs[sha] = chunk(git(repo, "cat-file", "blob", sha))
            pages[path] = sha
            chunks += [(path, c) for c in blobs[sha]]
    return pages, chunks


def main(repo, model_dir, *years):
    source = "questions.jsonl"
    if years[-1].endswith(".jsonl"):
        *years, source = years
    tag = "" if source == "questions.jsonl" else Path(source).stem + "_"
    embed = embedder(model_dir)
    rows = [json.loads(l) for l in open(Path(__file__).with_name(source), encoding="utf-8")]
    questions = list(dict.fromkeys(r["title"] for r in rows))
    Q = embed(questions)

    def top(chunks):
        sims = Q @ embed([c for _, c in chunks]).T
        return [[(chunks[j], float(s[j])) for j in np.argsort(-s)[:K]] for s in sims]

    for year in map(int, years):
        dates = [f"{year}-{m:02d}-01" for m in range(1, 13)] + [f"{year + 1}-01-01"]
        n, examples = Counter(), []
        events, passages = [], {}
        pages0, d0 = snapshot(repo, dates[0]); t0 = top(d0)
        for date in dates[1:]:
            pages1, d1 = snapshot(repo, date)
            if pages1 != pages0:
                t1 = top(d1)
                changed = {p for p in pages0 if pages1.get(p) != pages0[p]}
                texts = {c for _, c in d0}, {c for _, c in d1}
                plain0, plain1 = {plain(t) for t in texts[0]}, {plain(t) for t in texts[1]}
                for q, a, b in zip(questions, t0, t1):
                    before, after = [x for x, _ in a], [x for x, _ in b]
                    page, passage, new = classify(before, after, texts, changed)
                    n["page_deleted"] += page
                    same = {t for _, t in before} == {t for _, t in after}
                    n["page_deleted_same_evidence"] += page and same
                    n["passage_deleted"] += passage
                    n["new_text"] += new
                    n["missed_by_page"] += new and not page
                    n["missed_by_passage"] += new and not passage
                    if kind := stratum(page, passage, new, same):
                        n[kind] += 1
                        ids = []
                        for side in (a, b):
                            keys = [hashlib.sha1("\0".join(x).encode()).hexdigest()[:12] for x, _ in side]
                            passages.update(zip(keys, (x for x, _ in side)))
                            ids.append([[k, round(s, 4)] for k, (_, s) in zip(keys, side)])
                        events.append(dict(
                            date=date, q=q, kind=kind, before=ids[0], after=ids[1],
                            # False when the only difference is markup
                            real_change=any(plain(t) not in plain1 for _, t in before)
                            or any(plain(t) not in plain0 for _, t in after)))
                    if new and not page and after[0][1] not in texts[0]:
                        n["missed_by_page_top1"] += 1
                        examples.append([round(b[0][1], 2), date, q, before[0][0], after[0][0], after[0][1][:300]])
                t0 = t1
            pages0, d0 = pages1, d1
        out = dict(year=year, answer_months=12 * len(questions), **n)
        print(out, flush=True)
        events_file = Path(model_dir).parent / f"{tag}events_{year}.json"  # large, so not in git
        events_file.write_text(json.dumps({"events": events, "passages": passages}), encoding="utf-8")
        Path(__file__).with_name(f"{tag}reach_{year}.json").write_text(json.dumps(
            {"counts": out, "examples": sorted(examples, reverse=True)[:60]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
