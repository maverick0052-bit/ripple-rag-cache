"""Answer cache, router, request log, and Ripple: find the saved answers that a document change affects and delete them."""
import json, sqlite3, threading, time
import numpy as np
from ripple import llm
from ripple.prompts import NOT_IN_DOCS, answer_prompt, check_prompt, parse_verdict
from ripple.text import chunk, plain

K = 5
CACHE_THRESHOLD = 0.95  # a clearly wrong pair scores 0.92, see stage2/pairs.jsonl and threshold.json
CHECK_EFFORT = "medium"  # more reasoning tokens for the check, chosen on the first sample only
POPULAR = 2             # a wrong answer asked at least this often is repaired, a rarer one is deleted

SCHEMA = """
CREATE TABLE IF NOT EXISTS passages (id INTEGER PRIMARY KEY, page TEXT, text TEXT, vec BLOB);
CREATE TABLE IF NOT EXISTS answers (
  id INTEGER PRIMARY KEY, question TEXT UNIQUE, vec BLOB, answer TEXT, model TEXT, sources TEXT,
  asked INTEGER DEFAULT 1, pending INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS log (
  id INTEGER PRIMARY KEY, at REAL, kind TEXT, question TEXT, route TEXT, cache_hit INTEGER,
  tokens_in INTEGER, tokens_out INTEGER, latency_s REAL, wait_s REAL, cost_usd REAL);
CREATE TABLE IF NOT EXISTS changes (
  id INTEGER PRIMARY KEY, at REAL, pages TEXT, saved INTEGER, reached INTEGER, markup_only INTEGER,
  kept INTEGER, repaired INTEGER, deleted INTEGER, not_sure INTEGER, cost_usd REAL);
"""


def route(question, top_similarity):
    """Easy questions go to the small model: a short question that a passage matches closely."""
    return "small" if top_similarity >= 0.55 and len(question.split()) <= 12 else "large"


class Ripple:
    def __init__(self, path, embed, chat=llm.chat, check=False):
        """check: experimental. The small model checks the affected answers, and only the wrong or unclear ones go.
        It is off because it missed 2 of 8 wrong answers (stage4/results.json)."""
        self.path, self.embed, self.chat, self.check = str(path), embed, chat, check
        self.lock = threading.Lock()         # guards embedding, saving and the document version
        self.update_lock = threading.Lock()  # one document change at a time
        self.version = 0
        with self.db() as db:
            db.executescript(SCHEMA)

    def db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def vec(self, text):
        with self.lock:
            return self.embed([text])[0].astype(np.float32)

    @staticmethod
    def matrix(rows):
        return np.frombuffer(b"".join(r["vec"] for r in rows), np.float32).reshape(len(rows), -1)

    def top(self, db, vec):
        """The K closest passages, best first. shortcut: reads all vectors, use an index above about 50k passages."""
        rows = db.execute("SELECT page, text, vec FROM passages ORDER BY id").fetchall()
        if not rows:
            return [], []
        sims = self.matrix(rows) @ vec
        best = np.argsort(-sims, kind="stable")[:K]
        return [(rows[i]["page"], rows[i]["text"]) for i in best], [float(sims[i]) for i in best]

    def log(self, db, kind, question, route, hit, reply, latency):
        db.execute("INSERT INTO log (at, kind, question, route, cache_hit, tokens_in, tokens_out, latency_s, wait_s,"
                   " cost_usd) VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (time.time(), kind, question, route, hit, reply.get("tokens_in", 0), reply.get("tokens_out", 0),
                    latency, reply.get("wait_s", 0), reply.get("cost_usd", 0)))

    def generate(self, question, passages, sims):
        r = route(question, sims[0] if sims else 0)
        return r, self.chat(llm.SMALL if r == "small" else llm.LARGE, answer_prompt(question, passages))

    def ask(self, question):
        start, version = time.perf_counter(), self.version
        vec = self.vec(question)
        with self.db() as db:
            saved = db.execute("SELECT * FROM answers WHERE pending = 0").fetchall()
            if saved:
                sims = self.matrix(saved) @ vec
                i = int(np.argmax(sims))
                if sims[i] >= CACHE_THRESHOLD:
                    db.execute("UPDATE answers SET asked = asked + 1 WHERE id = ?", (saved[i]["id"],))
                    self.log(db, "ask", question, "cache", 1, {}, time.perf_counter() - start)
                    return {"answer": saved[i]["answer"], "route": "cache", "saved_question": saved[i]["question"],
                            "similarity": round(float(sims[i]), 3), "sources": json.loads(saved[i]["sources"])}
            passages, sims = self.top(db, vec)
        r, reply = self.generate(question, passages, sims)
        whole = reply["text"] and reply.get("finish") != "length"
        with self.lock, self.db() as db:
            self.log(db, "ask", question, r, 0, reply, time.perf_counter() - start - reply["wait_s"])
            if whole and version == self.version:  # do not save an answer from documents that have changed since
                db.execute("INSERT INTO answers (question, vec, answer, model, sources) VALUES (?,?,?,?,?) "
                           "ON CONFLICT (question) DO UPDATE SET answer = excluded.answer, model = excluded.model, "
                           "sources = excluded.sources, asked = asked + 1, pending = 0",
                           (question, vec.tobytes(), reply["text"], reply["model"], json.dumps(passages)))
        if not whole:
            raise RuntimeError("The model returned an incomplete answer")
        return {"answer": reply["text"], "route": r, "sources": passages}

    def update(self, documents):
        """documents: {page: text, or None to delete the page}. Returns what happened to the saved answers.

        Reached answers are blocked first, in the same transaction as the document change, so the service
        cannot give an old answer. Then they are deleted, or checked if the check is on. If the model limit stops
        the checks, the rest stay blocked, and the next update (an empty one is enough) continues with them.
        """
        with self.update_lock:
            n = dict(saved=0, reached=0, markup_only=0, kept=0, repaired=0, deleted=0, not_sure=0, cost_usd=0.0)
            new = {page: chunk(text) if text else [] for page, text in documents.items()}
            with self.lock:
                flat = [(page, t) for page, texts in new.items() for t in texts]
                vecs = self.embed([t for _, t in flat]).astype(np.float32) if flat else []
                with self.db() as db:
                    self.version += 1
                    db.executemany("DELETE FROM passages WHERE page = ?", [(p,) for p in new])
                    db.executemany("INSERT INTO passages (page, text, vec) VALUES (?,?,?)",
                                   [(p, t, v.tobytes()) for (p, t), v in zip(flat, vecs)])
                    for a in db.execute("SELECT * FROM answers").fetchall():
                        n["saved"] += 1
                        before = [tuple(s) for s in json.loads(a["sources"])]
                        after, _ = self.top(db, np.frombuffer(a["vec"], np.float32))
                        if not a["pending"] and {t for _, t in before} != {t for _, t in after}:
                            if {plain(t) for _, t in before} == {plain(t) for _, t in after}:
                                n["markup_only"] += 1
                                db.execute("UPDATE answers SET sources = ? WHERE id = ?", (json.dumps(after), a["id"]))
                            else:
                                n["reached"] += 1
                                db.execute("UPDATE answers SET pending = 1 WHERE id = ?", (a["id"],))
            try:
                self.check_pending(n)
            finally:
                with self.db() as db:
                    db.execute("INSERT INTO changes (at, pages, saved, reached, markup_only, kept, repaired, deleted,"
                               " not_sure, cost_usd) VALUES (?,?,?,?,?,?,?,?,?,?)",
                               (time.time(), json.dumps(sorted(documents)), n["saved"], n["reached"], n["markup_only"],
                                n["kept"], n["repaired"], n["deleted"], n["not_sure"], n["cost_usd"]))
            return n

    def spend(self, n, kind, question, r, reply):
        n["cost_usd"] += reply["cost_usd"]
        with self.db() as db:
            self.log(db, kind, question, r, 0, reply, reply["latency_s"])

    def check_pending(self, n):
        with self.db() as db:
            if not self.check:
                n["deleted"] = db.execute("DELETE FROM answers WHERE pending = 1").rowcount
                return
            pending = db.execute("SELECT * FROM answers WHERE pending = 1 ORDER BY asked DESC, id").fetchall()
        for a in pending:
            with self.db() as db:
                passages, sims = self.top(db, np.frombuffer(a["vec"], np.float32))
            check = self.chat(llm.SMALL, check_prompt(a["question"], a["answer"], passages), max_tokens=2000, effort=CHECK_EFFORT)
            self.spend(n, "check", a["question"], "small", check)
            verdict = parse_verdict(check["text"])
            if verdict == "not_answerable" and NOT_IN_DOCS not in a["answer"]:
                verdict = "not_sure"  # the passages of a real answer are gone
            new_text = None
            if verdict == "now_wrong" and a["asked"] >= POPULAR:
                r, reply = self.generate(a["question"], passages, sims)
                self.spend(n, "repair", a["question"], r, reply)
                if reply["text"] and reply.get("finish") != "length":
                    new_text = reply["text"]
            with self.db() as db:
                # "pending = 1": a user may have asked again and already saved a fresh answer
                if verdict in ("still_correct", "not_answerable"):
                    n["kept"] += 1
                    db.execute("UPDATE answers SET pending = 0, sources = ? WHERE id = ? AND pending = 1",
                               (json.dumps(passages), a["id"]))
                elif new_text:
                    n["repaired"] += 1
                    db.execute("UPDATE answers SET pending = 0, sources = ?, answer = ?, model = ? "
                               "WHERE id = ? AND pending = 1",
                               (json.dumps(passages), new_text, reply["model"], a["id"]))
                else:  # wrong and rarely asked, or not sure: the next person who asks gets a new answer
                    n["deleted"] += 1
                    n["not_sure"] += verdict == "not_sure"
                    db.execute("DELETE FROM answers WHERE id = ? AND pending = 1", (a["id"],))

    def stats(self):
        with self.db() as db:
            asks = [dict(r) for r in db.execute("SELECT * FROM log WHERE kind = 'ask'")]
            upkeep = db.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM log WHERE kind != 'ask'").fetchone()[0]
            answers = db.execute("SELECT COUNT(*), COALESCE(SUM(pending), 0) FROM answers").fetchone()
            passages = db.execute("SELECT COUNT(*), COUNT(DISTINCT page) FROM passages").fetchone()
            changes = [dict(r) for r in db.execute("SELECT * FROM changes ORDER BY id DESC LIMIT 20")]
            recent = [dict(r) for r in db.execute("SELECT * FROM log ORDER BY id DESC LIMIT 20")]
        latency = [r["latency_s"] for r in asks]
        # estimate: every question would have cost the mean of the large-model answers seen so far
        large = [r["cost_usd"] for r in asks if r["route"] == "large"]
        spent = sum(r["cost_usd"] for r in asks)
        return {
            "questions": len(asks), "routes": {k: sum(r["route"] == k for r in asks) for k in ("cache", "small", "large")},
            "p50_s": float(np.percentile(latency, 50)) if asks else None,
            "p95_s": float(np.percentile(latency, 95)) if asks else None,
            "answer_cost_usd": spent, "upkeep_cost_usd": upkeep,
            "large_only_cost_usd": len(asks) * sum(large) / len(large) if large else None,
            "saved_answers": answers[0], "blocked_answers": answers[1], "passages": passages[0], "pages": passages[1],
            "changes": changes, "recent": recent}
