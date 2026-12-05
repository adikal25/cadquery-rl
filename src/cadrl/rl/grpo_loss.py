"""GRPO's token-level clipped surrogate, written against an array namespace (numpy or mlx.core).

Kept apart from the MLX training loop so the math is testable anywhere.

Normalization is a token mean over the whole update batch: every real completion token in
the step weighs the same, so a micro-batch's loss is its masked sum divided by the token
count of the full batch, and summing micro-batch losses (and gradients) gives the batch loss.
The alternative, a per-sequence mean (original GRPO), gives each completion equal total
weight, so each token of a long completion is pushed 1/length as hard: long wrong programs
are penalized less per token than short wrong ones, which rewards rambling on failures.
The token mean has the opposite tilt: long completions carry more of the gradient, but a
token is never diluted by the length of the sequence it sits in.
"""

from __future__ import annotations

import numpy as np


def clipped_surrogate(new_logp, old_logp, adv, mask, eps: float, n_tokens: float, xp=np):
    """(loss, n_clipped) for one micro-batch.

    new_logp, old_logp, mask: [B, L], mask 1 on real completion tokens; adv: [B].
    loss = -sum(mask · min(r·A, clip(r, 1-eps, 1+eps)·A)) / n_tokens with r = exp(new - old).
    n_clipped counts real tokens where the clipped branch wins the min, i.e. where the token
    gets no gradient (r > 1+eps with A > 0, or r < 1-eps with A < 0).
    The log-ratio is masked before exp so padding can never produce inf · 0 = nan.
    """
    a = adv[:, None]
    ratio = xp.exp((new_logp - old_logp) * mask)
    unclipped = ratio * a
    clipped = xp.clip(ratio, 1.0 - eps, 1.0 + eps) * a
    obj = xp.minimum(unclipped, clipped)
    loss = -xp.sum(obj * mask) / n_tokens
    n_clipped = xp.sum(xp.where(clipped < unclipped, mask, 0.0 * mask))
    return loss, n_clipped
