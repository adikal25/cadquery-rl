import math

import numpy as np
import pytest

from cadrl.rl.preference import (
    PairRecord,
    dpo_loss,
    load_pairs,
    save_pairs,
    select_pair,
)
from cadrl.rl.rollout import Group

STOP = 99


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


def score(valid: bool, reward: float) -> dict:
    return {"status": "ok" if valid else "runtime_error", "valid": valid, "iou": reward, "d": None, "cd_cadcoder": None, "reward": reward}


def test_select_pair_takes_sampled_ids_and_adds_stop_to_finished_completions():
    g = Group("r1", "p", [1, 2], ["a", "b", "c"], [[5], [6, STOP], [7, 7]], [False, False, True], [score(True, 0.5), score(True, 0.9), score(False, 0.0)])
    p = select_pair(g, min_margin=0.1, stop_id=STOP)
    assert p is not None
    assert (p.kind, p.chosen_ids, p.rejected_ids) == ("valid_vs_invalid", [6, STOP], [7, 7])  # truncated: no stop added
    assert p.ref_chosen_logp is None


def test_pairs_file_round_trip(tmp_path):
    recs = [
        PairRecord("r1", "valid_vs_valid", [1, 2], [3, STOP], [4, 4, STOP], 0.9, 0.4, -10.5, -22.25),
        PairRecord("r2", "valid_vs_invalid", [1], [5], [6], 0.7, 0.0, -3.0, -1.0),
    ]
    save_pairs(tmp_path / "pairs.jsonl", recs)
    back = load_pairs(tmp_path / "pairs.jsonl")
    assert back == recs
    assert back[0].margin == pytest.approx(0.5) and back[0].n_tokens == 2 * 2 + 2 + 3
