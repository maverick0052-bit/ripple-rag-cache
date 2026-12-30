"""The prompts that the service and the experiments share."""
import re

NOT_IN_DOCS = "NOT IN THE DOCS"
VERDICTS = ("still_correct", "now_wrong", "not_sure", "not_answerable")


def passages_text(passages, limit=1500):
    """passages: (page, text) pairs. The limit keeps one very long passage from using the token budget."""
    return "\n\n".join(f"[{i}] {page}\n{text[:limit]}" for i, (page, text) in enumerate(passages, 1))


def answer_prompt(question, passages):
    return f"""Answer the question from the documentation passages only. Use at most 120 words.
Say exactly what to do and name the functions, parameters or commands.
If the passages do not answer the question, reply only: {NOT_IN_DOCS}

Question: {question}

Passages:
{passages_text(passages)}"""


def judge_prompt(question, answer, passages):
    """The reference verdict in the experiments. The service uses check_prompt."""
    return f"""A saved answer was written from an older version of the documentation.
Compare it with the CURRENT passages below and choose one verdict:

still_correct: the current passages support the answer, or do not contradict it. Extra detail in the passages does not make it wrong.
now_wrong: the current passages contradict the answer, replace what it recommends, or answer the question when the saved answer says "{NOT_IN_DOCS}".
not_answerable: the saved answer says "{NOT_IN_DOCS}" and the current passages do not answer the question either.
not_sure: you cannot tell from these passages.

Question: {question}

Saved answer: {answer}

Current passages:
{passages_text(passages)}

Reply with the verdict word on the first line and one short reason on the second line."""


def check_prompt(question, answer, passages):
    """The check that the small model does in the service. A saved refusal and a real answer need different questions:
    with one prompt for both, the small model found 1 of 4 wrong answers (stage1/verdicts.json)."""
    if NOT_IN_DOCS in answer:
        return f"""Do the passages below answer this question?

Question: {question}

Passages:
{passages_text(passages)}

A passage that is only about the same topic does not answer the question.
Reply now_wrong if a reader can answer the question from the passages. Reply not_answerable if not.
Reply with that one word on the first line and one short reason on the second line."""
    return f"""A user got the saved answer below. The documentation has changed since. Is there a conflict?

Question: {question}

Saved answer: {answer}

Current passages:
{passages_text(passages)}

Compare each function, parameter, command and version in the saved answer with the passages.
now_wrong: a passage says that a part of the answer is not allowed, removed, deprecated or replaced, or gives a different instruction for the same thing. Name the words in conflict.
still_correct: no passage is in conflict with the answer. If the passages do not mention a part of the answer, that is not a conflict.
not_sure: you cannot decide.
Reply with the verdict word on the first line and one short reason on the second line."""


def parse_verdict(text):
    """The first verdict word in the reply. Anything unclear is not_sure, never still_correct."""
    found = re.search("|".join(VERDICTS), text.lower().replace(" ", "_"))
    return found.group() if found else "not_sure"


def same_prompt(pairs):
    """pairs: (saved question, new question). The service would send one pair, the experiment sends several."""
    listed = "\n".join(f"{i}. A: {a} | B: {b}" for i, (a, b) in enumerate(pairs, 1))
    return f"""For each pair, can the complete answer to question A be given to a person who asks question B, with no change?
Say no if B asks about another feature, another error, another direction or another goal, or if you are not sure.

{listed}

Reply with one line for each pair: the number, then yes or no. No other text."""


def parse_same(text, n):
    """The yes/no list. A missing or unclear line is no, so an unclear reply never gives a cache hit."""
    found = dict(re.findall(r"(?mi)^\W*(\d+)\W+(yes|no)\b", text))
    return [found.get(str(i), "no").lower() == "yes" for i in range(1, n + 1)]
