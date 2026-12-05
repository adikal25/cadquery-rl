"""Shared by DPO, GRPO and the Phase 4 pilot: sample k completions per prompt, score them,
and compute per-token log-probabilities of given completions under a model.

Groups keep the sampled token ids, not only text: re-tokenizing decoded text can give a
different token sequence than the one the policy actually sampled, which would make GRPO's
ratio and DPO's reference log-probs refer to tokens the model never produced.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from cadrl.rl.signal import VerifierBudget


@dataclass
class Group:
    row_id: str
    prompt: str
    prompt_ids: list[int]
    texts: list[str]
    completion_ids: list[list[int]]
    truncated: list[bool]
    scores: list[dict]  # cadrl.verifier.Score as dicts (status, valid, iou, d, cd_cadcoder, reward, ...)

    @property
    def rewards(self) -> list[float]:
        return [s["reward"] for s in self.scores]


def sample_and_score(model, tok, rows: list[dict], k: int, temp: float, max_tokens: int, batch: int, verifier, budget: VerifierBudget, workers: int = 8) -> list[Group]:
    """k sampled completions per row, scored by the verifier; charges k·len(rows) calls up front."""
    import mlx.core as mx
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from cadrl.mlx_common import prompt_tokens

    budget.charge(k * len(rows))
    p_ids = [prompt_tokens(tok, r["prompt"]) for r in rows]
    flat = [p for p in p_ids for _ in range(k)]
    sampler = make_sampler(temp=temp)
    texts: list[str] = []
    ids: list[list[int]] = []
    for start in range(0, len(flat), batch):
        res = batch_generate(model, tok, flat[start : start + batch], max_tokens=max_tokens, sampler=sampler, completion_batch_size=batch, return_token_ids=True)
        texts += list(res.texts)
        ids += [list(t) for t in res.token_ids]
        mx.clear_cache()
    scores = verifier.score_many([(t, rows[i // k]["row_id"]) for i, t in enumerate(texts)], workers=workers)
    groups = []
    for i, r in enumerate(rows):
        sl = slice(i * k, (i + 1) * k)
        groups.append(
            Group(r["row_id"], r["prompt"], p_ids[i], texts[sl], ids[sl], [len(c) >= max_tokens for c in ids[sl]], [asdict(s) for s in scores[sl]])
        )
    return groups


def save_groups(path: Path, groups: list[Group]) -> None:
    with Path(path).open("a") as f:
        f.writelines(json.dumps(asdict(g)) + "\n" for g in groups)


def load_groups(path: Path) -> list[Group]:
    return [Group(**json.loads(line)) for line in Path(path).open()]


def token_logprobs(model, prompt_ids: list[list[int]], completion_ids: list[list[int]]):
    """Per-token log p(completion token | prefix) for a batch, right-padded.

    Returns (logp, mask), both shaped [B, max completion length]; mask is 1 on real
    completion tokens. Differentiable through ``model`` when called inside a grad.
    Full-vocab log-softmax is the memory peak (248k vocab), so keep B small.
    """
    import mlx.core as mx

    seqs = [p + c for p, c in zip(prompt_ids, completion_ids, strict=True)]
    T = max(len(s) for s in seqs)
    L = max(len(c) for c in completion_ids)
    pad = 0
    x = mx.array([s + [pad] * (T - len(s)) for s in seqs])
    logits = model(x[:, :-1]).astype(mx.float32)
    logp_all = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tok_lp = mx.take_along_axis(logp_all, x[:, 1:, None], axis=-1).squeeze(-1)  # [B, T-1]
    # Completion token j of row b sits at input position len(prompt)+j, predicted at index len(prompt)+j-1.
    rows = []
    for b, (p, c) in enumerate(zip(prompt_ids, completion_ids, strict=True)):
        start = len(p) - 1
        seg = tok_lp[b, start : start + len(c)]
        rows.append(mx.pad(seg, [(0, L - len(c))]) if len(c) < L else seg)
    logp = mx.stack(rows)
    mask = mx.array([[1.0] * len(c) + [0.0] * (L - len(c)) for c in completion_ids])
    return logp, mask
