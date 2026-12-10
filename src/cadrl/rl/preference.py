"""Backend-free parts of DPO: choosing a pair from a scored rollout group, laying out its tokens
for a training datum, and the loss. Kept free of tinker/torch so tests run anywhere.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from cadrl.rl.signal import PairKind, make_pair


@dataclass
class PairRecord:
    """One cached DPO pair. Reference log-probs are the frozen SFT model's summed completion
    log-probs; they stay None until the reference pass fills them in."""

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
        """Tokens run through the model per training pass (the prompt is fed twice)."""
        return 2 * len(self.prompt_ids) + len(self.chosen_ids) + len(self.rejected_ids)


def select_pair(group: dict, min_margin: float) -> PairRecord | None:
    """Best-vs-worst pair of one scored rollout group (see ``make_pair``), with sampled token ids.

    ``group`` is one line of ``rollouts.jsonl``: ``row_id``, ``prompt_ids`` and ``completions``,
    each completion holding its sampled ``tokens``, ``text`` and verifier score fields.
    Sampled tokens are used as-is (stop token included when the sampler emitted one), the same
    layout ``grpo_tinker`` trains on.
    """
    comps = group["completions"]
    p = make_pair(group["row_id"], "", [c["text"] for c in comps], [SimpleNamespace(**c) for c in comps], min_margin)
    if p is None:
        return None
    return PairRecord(
        group["row_id"],
        p.kind,
        group["prompt_ids"],
        comps[p.chosen_index]["tokens"],
        comps[p.rejected_index]["tokens"],
        p.chosen_reward,
        p.rejected_reward,
    )


def datum_arrays(prompt_ids: list[int], completion_ids: list[int]) -> tuple[list[int], list[int], list[float]]:
    """(model input, target tokens, weights) for next-token training on prompt + completion.

    Target i is the token after input position i, so the input drops the last completion token
    and the targets drop the first prompt token. Weights are 1 on completion targets only, so a
    weighted sum of target log-probs is the completion's log-probability.
    """
    if not prompt_ids or not completion_ids:
        raise ValueError("prompt and completion must be non-empty")
    ob = len(prompt_ids) - 1
    return prompt_ids + completion_ids[:-1], [0] * ob + completion_ids, [0.0] * ob + [1.0] * len(completion_ids)


def save_pairs(path: Path, pairs: list[PairRecord]) -> None:
    with Path(path).open("w") as f:
        f.writelines(json.dumps(asdict(p)) + "\n" for p in pairs)


def load_pairs(path: Path) -> list[PairRecord]:
    return [PairRecord(**json.loads(line)) for line in Path(path).open() if line.strip()]


def dpo_loss(xp, pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta: float):
    """Sigmoid DPO loss on summed completion log-probs, for a numpy-like namespace ``xp``
    (numpy in tests, torch in the Tinker custom loss).

    Returns (mean loss, z) where z = beta·((pi_c − ref_c) − (pi_r − ref_r)) is the implicit
    reward margin per pair. ``logaddexp(0, −z)`` is −log σ(z) without overflow for large |z|.
    """
    z = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    return xp.logaddexp(xp.zeros_like(z), -z).mean(), z
