import numpy as np
import pytest

from cadrl.rl.grpo_loss import clipped_surrogate

EPS = 0.2


def _batch(lengths, L=None):
    L = L or max(lengths)
    mask = np.array([[1.0] * n + [0.0] * (L - n) for n in lengths])
    return mask, float(mask.sum())


def test_ratio_one_gives_token_weighted_mean_advantage():
    mask, n = _batch([3, 1])
    adv = np.array([0.5, -0.3])
    lp = np.log(np.full(mask.shape, 0.4))
    loss, n_clip = clipped_surrogate(lp, lp, adv, mask, EPS, n)
    assert loss == pytest.approx(-(3 * 0.5 + 1 * -0.3) / 4)
    assert n_clip == 0


def test_micro_batch_losses_sum_to_batch_loss():
    mask, n = _batch([3, 2, 4])
    rng = np.random.default_rng(0)
    old = rng.normal(-1, 0.3, mask.shape)
    new = old + rng.normal(0, 0.1, mask.shape)
    adv = np.array([0.4, -0.2, 0.1])
    whole, _ = clipped_surrogate(new, old, adv, mask, EPS, n)
    parts = sum(clipped_surrogate(new[i : i + 1], old[i : i + 1], adv[i : i + 1], mask[i : i + 1], EPS, n)[0] for i in range(3))
    assert parts == pytest.approx(whole)


@pytest.mark.parametrize(
    ("ratio", "adv", "expected_obj", "clipped"),
    [
        (1.5, 1.0, 1.2, True),  # good token already pushed up past 1+eps: capped, no gradient
        (0.5, 1.0, 0.5, False),  # good token pushed down: unclipped, full gradient to recover
        (0.5, -1.0, -0.8, True),  # bad token already pushed down past 1-eps: capped
        (1.5, -1.0, -1.5, False),  # bad token pushed up: unclipped, full penalty
        (1.1, 1.0, 1.1, False),  # inside the trust region
    ],
)
def test_clipping_direction(ratio, adv, expected_obj, clipped):
    mask, n = _batch([1])
    old = np.array([[-1.0]])
    new = old + np.log(ratio)
    loss, n_clip = clipped_surrogate(new, old, np.array([adv]), mask, EPS, n)
    assert -loss == pytest.approx(expected_obj)
    assert n_clip == int(clipped)


def test_clip_fraction_counts_only_real_clipped_tokens():
    mask, n = _batch([3, 2], L=3)
    old = np.zeros(mask.shape)
    new = np.log(np.array([[1.5, 1.0, 1.3], [1.5, 1.5, 1.5]]))  # last entry of row 1 is padding
    _, n_clip = clipped_surrogate(new, old, np.array([1.0, 1.0]), mask, EPS, n)
    assert n_clip == 4  # rows: 2 of 3 real tokens clipped, 2 of 2; the clipped-looking pad is ignored
    assert n_clip / n == pytest.approx(0.8)


def test_masked_padding_contributes_nothing():
    mask, n = _batch([2, 1], L=4)
    rng = np.random.default_rng(1)
    old = rng.normal(-1, 0.3, mask.shape)
    new = old + rng.normal(0, 0.1, mask.shape)
    adv = np.array([0.3, -0.6])
    base, base_clip = clipped_surrogate(new, old, adv, mask, EPS, n)
    junk_new, junk_old = new.copy(), old.copy()
    junk_new[mask == 0] = 1e4  # would overflow exp if it leaked through
    junk_old[mask == 0] = -1e4
    loss, n_clip = clipped_surrogate(junk_new, junk_old, adv, mask, EPS, n)
    assert np.isfinite(loss)
    assert loss == pytest.approx(base)
    assert n_clip == base_clip


def test_zero_advantage_gives_zero_loss():
    mask, n = _batch([2, 2])
    lp = np.full(mask.shape, -0.7)
    loss, n_clip = clipped_surrogate(lp + 0.5, lp, np.zeros(2), mask, EPS, n)
    assert loss == 0 and n_clip == 0
