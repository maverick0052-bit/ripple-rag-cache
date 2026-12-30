import sys
from pathlib import Path
for d in ("stage1", "stage3"): sys.path.insert(0, str(Path(__file__).parent.parent / d))
from analyse import wilson
from policies import A1, A2, B, C, compare


def test_policies_on_a_case_that_can_be_done_by_hand():
    count, real = {A1: 10, A2: 10, B: 100, C: 20}, {A1: 10, A2: 10, B: 0, C: 10}
    p = compare(count, real, {A1: .5, A2: 0, B: 0, C: .5}, 1.0, 0.0, 300, 1.0, .1)
    assert p["estimated_wrong_events"] == 10
    assert p["delete by source page"] == dict(removed=130, wrong_answers_left=5, good_answers_removed=125, cost_usd=130, checks=0)
    assert p["Ripple (reach, then check)"] == dict(removed=10, wrong_answers_left=0, good_answers_removed=0, cost_usd=13, checks=30)


def test_wilson_is_not_zero_width_for_no_cases():
    assert wilson(0, 28)[1] > .1
