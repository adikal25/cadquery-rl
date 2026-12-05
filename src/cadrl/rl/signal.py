"""Turning scored sample groups into training signal: DPO pairs and GRPO advantages.

Both branches start from the same thing: a prompt and k completions, each scored by the
shared verifier. DPO keeps one chosen/rejected pair per prompt; GRPO keeps every completion
with an advantage relative to its group. Everything here is backend-free (no MLX) so it can
be tested anywhere and shared by the Phase 4 pilot report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol


class Scored(Protocol):
    """The fields of ``cadrl.verifier.Score`` this module reads."""

    valid: bool
    iou: float
    reward: float


PairKind = Literal["valid_vs_valid", "valid_vs_invalid"]


@dataclass(frozen=True)
class Pair:
    row_id: str
    prompt: str
    chosen: str
    rejected: str
    chosen_reward: float
    rejected_reward: float
    kind: PairKind
    chosen_index: int  # position in the group, to recover the sampled token ids
    rejected_index: int

    @property
    def margin(self) -> float:
        return self.chosen_reward - self.rejected_reward


def make_pair(row_id: str, prompt: str, completions: list[str], scores: list[Scored], min_margin: float) -> Pair | None:
    """Best-vs-worst pair for one prompt, or None when the group gives no clear preference.

    None when the reward gap is below ``min_margin`` (ties, near ties, all invalid) or when
    the chosen completion is itself invalid: DPO would then push up a broken program.
    """
    if len(completions) != len(scores):
        raise ValueError(f"{len(completions)} completions but {len(scores)} scores")
    if len(scores) < 2:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i].reward)
    lo, hi = order[0], order[-1]
    best, worst = scores[hi], scores[lo]
    if not best.valid or best.reward - worst.reward < min_margin or completions[hi] == completions[lo]:
        return None
    kind: PairKind = "valid_vs_valid" if worst.valid else "valid_vs_invalid"
    return Pair(row_id, prompt, completions[hi], completions[lo], best.reward, worst.reward, kind, hi, lo)


def group_advantages(rewards: list[float]) -> list[float]:
    """Reward minus the group mean (no std division).

    Dividing by the group std would blow tiny reward differences up to unit size, so a group
    of near misses would be pushed as hard as a group with one clear success.
    A group with equal rewards yields all-zero advantages and contributes no gradient.
    """
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def is_zero_variance(rewards: list[float], tol: float = 1e-9) -> bool:
    return max(rewards) - min(rewards) <= tol


class BudgetExhausted(RuntimeError):
    pass


class VerifierBudget:
    """Counts verifier calls so DPO and GRPO spend the same number.

    Every scored completion counts, including parse failures, invalid programs and members
    of tied groups. Calibration calls are counted on a separate meter and never against the
    training budget.
    """

    def __init__(self, limit: int):
        if limit < 0:
            raise ValueError("limit must be non-negative")
        self.limit = limit
        self.used = 0
        self.calibration = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def charge(self, n: int) -> None:
        """Reserve n calls before scoring them; raises instead of overspending."""
        if n > self.remaining:
            raise BudgetExhausted(f"need {n} verifier calls, {self.remaining} of {self.limit} left")
        self.used += n

    def charge_calibration(self, n: int) -> None:
        self.calibration += n

    def state(self) -> dict:
        return {"limit": self.limit, "used": self.used, "calibration": self.calibration}

    @classmethod
    def from_state(cls, state: dict) -> VerifierBudget:
        b = cls(state["limit"])
        b.used, b.calibration = state["used"], state["calibration"]
        return b
