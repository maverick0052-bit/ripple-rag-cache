import re
import numpy as np
import pytest
from ripple import core, llm
from ripple.core import Ripple, route

WORDS = "red blue green cat dog fish install port cookie".split()


def embed(texts):
    """A small fake: one number for each known word."""
    v = np.array([[len(re.findall(w, t.lower())) for w in WORDS] + [0.01] for t in texts], float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Model:
    """Writes the first line of the best passage as the answer. The verdict is set by the test."""
    def __init__(self): self.calls, self.verdict, self.fail = [], "still_correct", None

    def __call__(self, model, prompt, max_tokens=0, effort="low"):
        kind = "answer" if effort == "low" else "check"
        self.calls.append((kind, model))
        if self.fail == kind: raise llm.LimitReached(800)
        text = self.verdict if kind == "check" else prompt.split("[1] ")[-1].split("\n")[1]
        return dict(text=text, model=model, finish="stop", tokens_in=10, tokens_out=5, latency_s=.1, wait_s=0,
                    cost_usd=.001)


def page(text): return text + "\n\n" + "filler words here " * 4


@pytest.fixture
def r(tmp_path):
    r = Ripple(tmp_path / "t.db", embed, Model(), check=True)
    r.update({"cat.md": page("cat port is 80"), "dog.md": page("dog port is 90")})
    r.chat.calls.clear()
    return r


def test_second_ask_comes_from_the_cache_without_a_model_call(r):
    assert r.ask("cat port")["route"] != "cache"
    hit = r.ask("cat port")
    assert (hit["route"], hit["answer"], len(r.chat.calls)) == ("cache", "cat port is 80", 1)


def test_change_that_reaches_nothing_makes_no_model_call(r, monkeypatch):
    monkeypatch.setattr(core, "K", 1)
    r.ask("cat port"); r.chat.calls.clear()
    assert r.update({"fish.md": page("fish is green")})["reached"] == 0
    assert r.chat.calls == [] and r.ask("cat port")["route"] == "cache"


def test_markup_change_keeps_the_answer_without_a_model_call(r):
    r.ask("cat port"); r.chat.calls.clear()
    n = r.update({"cat.md": page("<b>cat</b> port is 80")})
    assert (n["markup_only"], n["reached"], r.chat.calls) == (1, 0, [])


def test_added_page_reaches_an_answer_and_a_good_answer_is_kept(r):
    r.ask("cat port"); r.chat.calls.clear()
    n = r.update({"new.md": page("cat cat port notes")})
    assert (n["reached"], n["kept"], [k for k, _ in r.chat.calls]) == (1, 1, ["check"])
    assert r.ask("cat port")["route"] == "cache"


def test_wrong_popular_answer_is_repaired_and_a_rare_one_is_deleted(r):
    r.ask("cat port"); r.ask("cat port"); r.ask("dog port")
    r.chat.verdict = "now_wrong"
    n = r.update({"cat.md": page("cat port is 81"), "dog.md": page("dog port is 91")})
    assert (n["repaired"], n["deleted"]) == (1, 1)
    assert r.ask("cat port") | {"sources": 0} == {"answer": "cat port is 81", "route": "cache", "similarity": 1.0,
                                                  "saved_question": "cat port", "sources": 0}
    assert r.ask("dog port")["route"] != "cache"


def test_not_sure_is_deleted(r):
    r.ask("cat port"); r.ask("cat port")
    r.chat.verdict = "not_sure"
    assert r.update({"cat.md": page("cat port is 81")})["not_sure"] == 1
    assert r.ask("cat port")["route"] != "cache"


def test_limit_during_checks_blocks_the_old_answer_until_a_later_update(r):
    r.ask("cat port"); r.chat.fail = "check"
    with pytest.raises(llm.LimitReached):
        r.update({"cat.md": page("cat port is 81")})
    assert r.stats()["blocked_answers"] == 1
    r.chat.fail = "answer"
    with pytest.raises(llm.LimitReached):
        r.ask("cat port")  # not served from the cache
    r.chat.fail = None
    assert r.update({})["kept"] == 1 and r.stats()["blocked_answers"] == 0


def test_answer_is_not_saved_when_documents_change_while_the_model_writes(r):
    model = r.chat
    def slow(name, prompt):
        r.chat = model
        r.update({"cat.md": page("cat port is 81")})
        return model(name, prompt)
    r.chat = slow
    r.ask("cat port")
    assert r.stats()["saved_answers"] == 0


def test_deleted_page_leaves_the_index(r):
    r.update({"cat.md": None})
    assert r.stats()["pages"] == 1


def test_route():
    assert route("How to set a cookie?", .7) == "small"
    assert route("How to set a cookie?", .4) == route("why " * 13, .9) == "large"


def test_changed_number_after_a_less_than_sign_is_a_real_change(r):
    r.update({"cat.md": page("cat port retries < 5 and wait > 3")})
    r.ask("cat port")
    assert r.update({"cat.md": page("cat port retries < 9 and wait > 3")})["reached"] == 1


def test_check_is_logged_when_the_repair_hits_the_limit(r):
    r.ask("cat port"); r.ask("cat port")
    r.chat.verdict, r.chat.fail = "now_wrong", "answer"
    with pytest.raises(llm.LimitReached):
        r.update({"cat.md": page("cat port is 81")})
    assert r.stats()["changes"][0]["cost_usd"] == .001 and r.stats()["upkeep_cost_usd"] == .001


def test_retry_of_a_blocked_answer_does_not_count_as_reached_again(r):
    r.ask("cat port"); r.chat.fail = "check"
    with pytest.raises(llm.LimitReached):
        r.update({"cat.md": page("cat port is 81")})
    r.chat.fail = None
    n = r.update({})
    assert (n["reached"], n["kept"]) == (0, 1)


def test_not_answerable_does_not_keep_a_real_answer(r):
    r.ask("cat port"); r.chat.verdict = "not_answerable"
    assert r.update({"cat.md": None})["deleted"] == 1


def test_cost_of_a_cut_reply_is_logged(r):
    model = r.chat
    r.chat = lambda *a, **k: {**model(*a, **k), "finish": "length"}
    with pytest.raises(RuntimeError):
        r.ask("cat port")
    assert r.stats()["answer_cost_usd"] == .001 and r.stats()["saved_answers"] == 0


def test_without_the_check_every_reached_or_blocked_answer_is_deleted_with_no_model_call(r):
    r.ask("cat port"); r.ask("dog port"); r.chat.fail = "check"
    with pytest.raises(llm.LimitReached):
        r.update({"cat.md": page("cat port is 81")})  # leaves blocked answers
    assert r.stats()["blocked_answers"] > 0
    off = Ripple(r.path, embed, r.chat); r.chat.calls.clear()
    assert off.update({"dog.md": page("<b>dog</b> port is 90")})["deleted"] > 0  # the markup change reaches nothing new
    assert off.stats()["blocked_answers"] == 0 and r.chat.calls == []
    r.chat.fail = None
    off.ask("cat port"); r.chat.calls.clear()
    n = off.update({"cat.md": page("cat port is 82")})
    assert (n["reached"], n["deleted"], r.chat.calls) == (1, 1, [])
    assert off.ask("cat port")["answer"] == "cat port is 82"
