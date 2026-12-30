"""Split, compare and embed text. The replay and the service share these."""
import re
import numpy as np


def chunk(text, size=800):
    """Split on headings, then on blank lines, into pieces of about `size` characters."""
    out = []
    for section in re.split(r"(?m)^(?=#{1,4} )", text):
        buf = ""
        for para in section.split("\n\n"):
            if buf and len(buf) + len(para) > size:
                out.append(buf.strip())
                buf = ""
            buf += para + "\n\n"
        out.append(buf.strip())
    return [c for c in out if len(c) > 40]


TAGS = "a|abbr|b|br|code|dfn|div|em|font|i|img|kbd|li|p|pre|small|span|strong|sub|sup|u|ul"


def plain(text):
    """The words of a passage without its markup, to tell a cosmetic edit from a real one."""
    text = re.sub(r"\{[*!].*?docs_src/([\w/]+).*?[*!]\}", r" \1 ", text)
    text = re.sub(rf"</?(?:{TAGS})\b[^>]*>", " ", text)
    text = re.sub(r"\{ *#[\w-]+ *\}|hl_lines=\"[^\"]*\"|(?m:^(///|!!!|\?\?\?).*$)", " ", text)
    return " ".join(re.findall(r"\w+|[<>=!]+", text.lower()))


def embedder(model_dir, threads=1):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    tok.enable_truncation(256)
    tok.enable_padding()
    opts = ort.SessionOptions(); opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(f"{model_dir}/model.onnx", opts)
    cache = {}  # shortcut: never emptied (about 2 KB per text), add a limit above about 1M texts

    def embed(texts):
        todo = sorted({t for t in texts if t not in cache}, key=len)
        for i in range(0, len(todo), 64):
            enc = tok.encode_batch(todo[i:i + 64])
            ids = np.array([e.ids for e in enc]); mask = np.array([e.attention_mask for e in enc])
            h = sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            cache.update(zip(todo[i:i + 64], v / np.linalg.norm(v, axis=1, keepdims=True)))
        return np.stack([cache[t] for t in texts])
    return embed
