from dataclasses import dataclass

import pytest

from cadrl.rl.signal import (
    BudgetExhausted,
    VerifierBudget,
    make_pair,
)


@dataclass
class S:
    valid: bool
    iou: float
    reward: float


def ok(iou: float) -> S:
    return S(True, iou, 0.10 + 0.70 * iou + 0.20 * iou)  # stand-in for the hybrid reward


BAD = S(False, 0.0, 0.0)


def test_pair_is_best_vs_worst_with_kind():
    comps = ["a", "b", "c"]
    p = make_pair("r1", "prompt", comps, [ok(0.5), BAD, ok(0.9)], min_margin=0.1)
    assert p is not None
    assert (p.chosen, p.rejected, p.kind) == ("c", "b", "valid_vs_invalid")
    assert (p.chosen_index, p.rejected_index) == (2, 1)
    assert p.margin == pytest.approx(ok(0.9).reward)


def test_valid_vs_valid_pair():
    p = make_pair("r1", "x", ["a", "b"], [ok(0.2), ok(0.95)], min_margin=0.1)
    assert p is not None and p.kind == "valid_vs_valid" and p.chosen == "b"


@pytest.mark.parametrize(
    "scores",
    [
        [BAD, BAD, BAD],  # all invalid: nothing worth pushing up
        [ok(0.8), ok(0.8)],  # tie
        [ok(0.80), ok(0.82)],  # below margin
    ],
)
def test_no_pair_without_clear_preference(scores):
    assert make_pair("r", "x", [str(i) for i in range(len(scores))], scores, min_margin=0.1) is None


def test_identical_text_gives_no_pair():
    assert make_pair("r", "x", ["same", "same"], [ok(0.9), BAD], min_margin=0.1) is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        make_pair("r", "x", ["a"], [ok(0.1), ok(0.2)], min_margin=0.0)


def test_budget_refuses_to_overspend_and_round_trips():
    b = VerifierBudget(16)
    b.charge(8)
    b.charge_calibration(100)
    with pytest.raises(BudgetExhausted):
        b.charge(9)
    assert b.used == 8 and b.remaining == 8
    b2 = VerifierBudget.from_state(b.state())
    assert b2.state() == {"limit": 16, "used": 8, "calibration": 100}
