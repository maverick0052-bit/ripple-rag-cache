import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parent.parent))
from stage4 import run


def test_parse_better():
    assert run.parse_better("First better\nIt is correct.") == "first"
    assert run.parse_better("**second better**") == "second"
    assert run.parse_better("Equal") == "equal" and run.parse_better("I cannot tell") is None


def test_sign_test():
    assert run.sign_test(5, 5) == 1.0 and run.sign_test(0, 0) == 1.0
    assert run.sign_test(6, 0) == pytest.approx(2 / 64)
