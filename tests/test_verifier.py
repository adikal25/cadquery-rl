import math

import pytest

from cadrl.geometry import RewardConfig, calibrate_beta, hybrid_reward
from cadrl.program import extract_program, normalize_reference
from cadrl.sandbox import Limits, run_program
from cadrl.verifier import Verifier, save_reference

BOX = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 1, 1, centered=False)\n"
FAST = Limits(timeout_s=10)


@pytest.fixture(scope="module")
def verifier(tmp_path_factory):
    d = tmp_path_factory.mktemp("refs")
    res = run_program(BOX, FAST)
    assert res.valid
    save_reference(d / "box.npz", "box", res.meshes)
    return Verifier(d, limits=FAST)


def test_identical_scores_one(verifier):
    s = verifier.score_program(BOX, "box")
    assert s.valid and s.iou == pytest.approx(1.0, abs=1e-6) and s.d == pytest.approx(0.0, abs=1e-3)
    assert s.reward == pytest.approx(1.0, abs=1e-3)


def test_half_overlap(verifier):
    code = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 1, 1, centered=False).translate((0.5, 0, 0))\n"
    s = verifier.score_program(code, "box")
    assert s.iou == pytest.approx(1 / 3, abs=1e-4)  # |A∩B| = 0.5, |A∪B| = 1.5


def test_disjoint_is_valid_zero_iou(verifier):
    code = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 1, 1).translate((10, 0, 0))\n"
    s = verifier.score_program(code, "box")
    assert s.valid and s.iou == 0.0 and 0.10 <= s.reward < 0.11


def test_invalid_scores_zero(verifier):
    s = verifier.score_completion("```python\nimport cadquery as cq\nresult = cq.Workplane('XY').rect(1,1)\n```", "box")
    assert not s.valid and s.reward == 0.0 and s.status == "invalid_solid"


def test_parse_error(verifier):
    assert verifier.score_completion("no code here", "box").status == "parse_error"


def test_extract_program():
    assert extract_program("x\n```python\na=1\n```\n```python\nb=2\n```") == "b=2\n"
    assert extract_program("```python\nimport cadquery as cq\nresult=1") is None  # truncated fence


def test_normalize_reference_renames_r_only_as_name():
    src = "import cadquery as cq\nr = cq.Workplane('XY').box(1,1,1)\n# This will result in r\nx = {'r': 1}\nr = r.edges().fillet(0.1)\n#show_object(r)\n"
    out = normalize_reference(src)
    assert "result = result.edges()" in out and "'r'" in out and "show_object" not in out
    assert "# This will result in r" in out


def test_reward_shape():
    cfg = RewardConfig(beta=7.0)
    assert hybrid_reward(False, 1.0, 0.0, cfg) == 0.0
    assert hybrid_reward(True, 0.0, math.log(2) / 7.0, cfg) == pytest.approx(0.10 + 0.10)
    assert calibrate_beta([1e-6]) == 15.0 and calibrate_beta([1.0]) == 3.0
