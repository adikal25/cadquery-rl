import math

import numpy as np
import pytest

from cadrl.rl.preference import (
    PairRecord,
    datum_arrays,
    dpo_loss,
    load_pairs,
    save_pairs,
    select_pair,
)


def test_loss_is_log2_when_policy_equals_reference():
    pi = np.array([-12.0, -40.0])
    loss, z = dpo_loss(np, pi, pi - 3.0, pi, pi - 3.0, beta=0.1)
    assert loss == pytest.approx(math.log(2))
    assert z == pytest.approx([0.0, 0.0])


def test_loss_falls_as_chosen_logprob_rises():
    ref_c, ref_r = np.array([-20.0]), np.array([-25.0])
    losses = [float(dpo_loss(np, ref_c + d, ref_r, ref_c, ref_r, beta=0.1)[0]) for d in (-5.0, 0.0, 5.0, 50.0)]
    assert losses == sorted(losses, reverse=True) and losses[-1] < 0.01


def test_loss_is_finite_for_large_margins():
    loss, _ = dpo_loss(np, np.array([-1e4]), np.array([0.0]), np.array([0.0]), np.array([0.0]), beta=1.0)
    assert np.isfinite(loss) and loss == pytest.approx(1e4)


def comp(tokens: list[int], valid: bool, reward: float) -> dict:
    return {"tokens": tokens, "text": str(tokens), "valid": valid, "iou": reward, "reward": reward, "status": "ok" if valid else "runtime_error"}


def test_select_pair_uses_sampled_tokens_of_best_and_worst():
    g = {"row_id": "r1", "prompt_ids": [1, 2], "completions": [comp([5], True, 0.5), comp([6, 9], True, 0.9), comp([7, 7], False, 0.0)]}
    p = select_pair(g, min_margin=0.05)
    assert p is not None
    assert (p.kind, p.chosen_ids, p.rejected_ids, p.prompt_ids) == ("valid_vs_invalid", [6, 9], [7, 7], [1, 2])
    assert p.ref_chosen_logp is None


def test_select_pair_skips_surface_sampling_noise():
    # Same solid built two ways: IoU 1.0 for both, reward differs only by Chamfer sampling noise.
    g = {"row_id": "r1", "prompt_ids": [1], "completions": [comp([5], True, 0.9990), comp([6], True, 0.9890)]}
    assert select_pair(g, min_margin=0.05) is None


def test_datum_arrays_align_targets_with_inputs():
    inp, tgt, w = datum_arrays([10, 11, 12], [20, 21])
    assert inp == [10, 11, 12, 20]  # last completion token is only a target
    assert tgt == [0, 0, 20, 21]  # target i follows input i: 12→20, 20→21
    assert w == [0.0, 0.0, 1.0, 1.0]
    assert len(inp) == len(tgt) == len(w)
    # Weighted sum of target log-probs is the completion log-prob.
    lp = np.array([-9.0, -9.0, -0.5, -0.25])
    assert float(lp @ np.array(w)) == pytest.approx(-0.75)


def test_datum_arrays_rejects_empty_completion():
    with pytest.raises(ValueError):
        datum_arrays([1, 2], [])


def test_pairs_file_round_trip(tmp_path):
    recs = [
        PairRecord("r1", "valid_vs_valid", [1, 2], [3, 9], [4, 4, 9], 0.9, 0.4, -10.5, -22.25),
        PairRecord("r2", "valid_vs_invalid", [1], [5], [6], 0.7, 0.0, -3.0, -1.0),
    ]
    save_pairs(tmp_path / "pairs.jsonl", recs)
    back = load_pairs(tmp_path / "pairs.jsonl")
    assert back == recs
    assert back[0].margin == pytest.approx(0.5) and back[0].n_tokens == 2 * 2 + 2 + 3
