"""Stage 2, threshold study, step 4: does another sentence model separate the labelled pairs better? No Groq calls.

Usage: python stage2/models.py MODEL_DIR CANDIDATES_DIR      (download names are in REPORT.md)
"yes" pairs need the same answer. "no" pairs do not. Unclear pairs are left out. The threshold in each row is the
lowest one that lets at most N wrong pairs hit, so it is chosen on the same pairs: an optimistic result.
"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
sys.argv[1:], (MODEL, CANDIDATES) = sys.argv[1:2], sys.argv[1:3]
from reworded import REWORDED, questions
from threshold import UNCLEAR, YES, pairs


def scorer(folder, pooling):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{folder}/tokenizer.json")
    tok.enable_truncation(256); tok.enable_padding()
    sess = ort.InferenceSession(f"{folder}/model.onnx")
    names = {i.name for i in sess.get_inputs()}

    def run(batch):
        out = []
        for i in range(0, len(batch), 64):
            enc = tok.encode_batch(batch[i:i + 64])
            feed = {"input_ids": np.array([e.ids for e in enc]), "attention_mask": np.array([e.attention_mask for e in enc]),
                    "token_type_ids": np.array([e.type_ids for e in enc])}
            h = sess.run(None, {k: v for k, v in feed.items() if k in names})[0]
            m = feed["attention_mask"][..., None]
            out.append(h if pooling == "pair" else h[:, 0] if pooling == "first" else (h * m).sum(1) / m.sum(1))
        return np.concatenate(out)

    def score(ab):
        if pooling == "pair":  # reads both questions together; mean of both orders
            return (run([list(p) for p in ab]) + run([[b, a] for a, b in ab]))[:, 0] / 2
        texts = sorted({t for p in ab for t in p}, key=len)
        at, v = {t: i for i, t in enumerate(texts)}, run(texts)
        a, b = v[[at[p[0]] for p in ab]], v[[at[p[1]] for p in ab]]
        return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    return score


yes = [(p["a"], p["b"]) for p in pairs if p["id"] in YES]
no = [(p["a"], p["b"]) for p in pairs if p["id"] not in YES | UNCLEAR]
reworded = list(REWORDED.items())
others = [(a, b) for i, a in enumerate(questions) for b in questions[i + 1:]]  # from 92 questions with different answers
close = scorer(MODEL, "mean")(others)
others = [others[i] for i in np.argsort(-close)[:400]]  # the closest ones, a cache never asks about the rest
results = []
for name, folder, pooling in (("all-MiniLM-L6-v2 (now)", MODEL, "mean"), ("bge-small-en-v1.5", CANDIDATES + "/bge", "first"),
                              ("paraphrase-MiniLM-L6-v2", CANDIDATES + "/para", "mean"), ("all-mpnet-base-v2", CANDIDATES + "/mpnet", "mean"),
                              ("quora-distilroberta-base (pair model)", CANDIDATES + "/quora-ce", "pair")):
    score = scorer(folder, pooling)
    y, n, r, o = (score(x) for x in (yes, no, reworded, others))
    for allowed in (0, 1, 3):
        t = np.sort(n)[-allowed - 1]
        results.append(dict(model=name, wrong_allowed=allowed, threshold=round(float(t), 3), yes_caught=f"{(y > t).sum()} of {len(y)}",
                            reworded_caught=f"{(r > t).sum()} of {len(r)}", wrong_pairs=f"{(n > t).sum()} of {len(n)}",
                            different_questions_hit=f"{(o > t).sum()} of {len(o)}"))
        print(*results[-1].values(), sep=" | ", flush=True)
    print("   most similar wrong pair:", no[int(n.argmax())])
    print("   most similar different questions:", others[int(o.argmax())])
(HERE / "models.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
