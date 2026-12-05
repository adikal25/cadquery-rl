"""Backend-free parts of DPO: picking a pair's token ids from a sampled group, the cached pair
record, and the loss. Kept out of ``cadrl.train.dpo`` so tests run without MLX, pydantic or yaml.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from cadrl.rl.rollout import Group
from cadrl.rl.signal import PairKind, make_pair


@dataclass
class PairRecord:
    """One cached DPO pair. Reference log-probs are summed over completion tokens under the
    frozen SFT model; they stay None until the ``pairs`` step fills them in."""

    row_id: str
    kind: PairKind
    prompt_ids: list[int]
    chosen_ids: list[int]
    rejected_ids: list[int]
    chosen_reward: float
    rejected_reward: float
    ref_chosen_logp: float | None = None
    ref_rejected_logp: float | None = None

    @property
    def margin(self) -> float:
        return self.chosen_reward - self.rejected_reward

    @property
    def n_tokens(self) -> int:
        """Tokens run through the model per training pass (prompt is fed twice)."""
        return 2 * len(self.prompt_ids) + len(self.chosen_ids) + len(self.rejected_ids)


def with_stop(ids: list[int], truncated: bool, stop_id: int) -> list[int]:
    """Append the end-of-turn token to a finished completion if the sampler left it off, so
    DPO also scores when to stop, matching the SFT layout (answer + ``<|im_end|>``)."""
    if truncated or (ids and ids[-1] == stop_id):
        return list(ids)
    return [*ids, stop_id]


def select_pair(group: Group, min_margin: float, stop_id: int) -> PairRecord | None:
    """Best-vs-worst pair of a scored group (see ``make_pair``) with the sampled token ids."""
    scores = [SimpleNamespace(**s) for s in group.scores]
    p = make_pair(group.row_id, group.prompt, group.texts, scores, min_margin)
    if p is None:
        return None
    c, r = p.chosen_index, p.rejected_index
    return PairRecord(
        group.row_id,
        p.kind,
        group.prompt_ids,
        with_stop(group.completion_ids[c], group.truncated[c], stop_id),
        with_stop(group.completion_ids[r], group.truncated[r], stop_id),
        p.chosen_reward,
        p.rejected_reward,
    )


def save_pairs(path: Path, pairs: list[PairRecord]) -> None:
    with Path(path).open("w") as f:
        f.writelines(json.dumps(asdict(p)) + "\n" for p in pairs)


def load_pairs(path: Path) -> list[PairRecord]:
    return [PairRecord(**json.loads(line)) for line in Path(path).open()]


def dpo_loss(xp, pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta: float):
    """Sigmoid DPO loss on summed completion log-probs, for any numpy-like namespace ``xp``
    (numpy in tests, ``mlx.core`` in training).

    Returns (mean loss, z) where z = beta·((pi_c − ref_c) − (pi_r − ref_r)) is the implicit
    reward margin per pair. ``logaddexp(0, −z)`` is −log σ(z) without overflow for large |z|.
    """
    z = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    return xp.logaddexp(xp.zeros_like(z), -z).mean(), z
