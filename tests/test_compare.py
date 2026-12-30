import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "stage2"))
from compare import parse_grades, summary


def test_grades_need_both_lines():
    assert parse_grades("A: good\n**B: bad**") == {"A": "good", "B": "bad"}
    assert parse_grades("A: good") is None


def test_summary():
    s = summary([(0, "large", 1, .1), (1, "cache", 3, 0)], ["good", "partly"])
    assert (s["cost_usd"], s["p50_s"], s["quality"]) == (.1, 2, .75)


def test_unclear_same_reply_is_no():
    from ripple.prompts import parse_same
    assert parse_same("1. yes\n2: No\n4 - YES", 4) == [True, False, False, True]
