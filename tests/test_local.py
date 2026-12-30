import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "local"))
import run


def test_replay_counts_hits_checks_and_misses():
    stream = [("new", "a", "a"), ("repeat", "a", "a"), ("reworded", "b", "a"), ("new", "c", "c")]
    close = [["", 0.0], ["a", 1.0], ["a", 0.8], ["a", 0.75]]
    answer = {"large": {q: (2.0, 0.1) for q in "abc"}}
    grade = {q: {"large": "good"} for q in "abc"}
    args = (stream, close, dict.fromkeys("abc", 0.0), answer, grade, lambda q: "large")
    assert [r[0] for r in run.replay(*args, cached=False)] == ["large"] * 4
    assert [r[0] for r in run.replay(*args)] == ["large", "cache", "large", "large"]
    said, extra = {("a", "b"): True, ("a", "c"): False}, {("a", "b"): (0.5, 0.01), ("a", "c"): (0.5, 0.01)}
    out = run.replay(*args, said=said, said_grade={("a", "b"): {"large": "partly"}}, said_s=extra)
    assert out[2] == ("cache", 0.5, 0.01, "partly")
    assert out[3][:2] == ("large", 2.5) and abs(out[3][2] - 0.11) < 1e-9  # a "no" costs time and money too


def test_check_result_counts_each_side():
    r = run.check_result({1: True, 2: True, 3: False, 4: False, 5: False}, kept={1, 3})
    assert (r["wrong_found"], r["good_removed"]) == ("1 of 2", "2 of 3")
