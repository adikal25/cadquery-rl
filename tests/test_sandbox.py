import pytest

from cadrl.sandbox import Limits, run_program

FAST = Limits(timeout_s=5, memory_mb=1024)

CASES = {
    "box": ("import cadquery as cq\nresult = cq.Workplane('XY').box(1,2,3)\n", "ok"),
    "two_disjoint_solids": (
        "import cadquery as cq\nresult = cq.Workplane('XY').box(1,1,1).union(cq.Workplane('XY').box(1,1,1).translate((3,0,0)))\n",
        "ok",
    ),
    "infinite_loop": ("while True: pass\n", "timeout"),
    "import_os": ("import os\nresult = os.listdir('/')\n", "runtime_error"),
    "import_subprocess_from": ("from subprocess import run\n", "runtime_error"),
    "open_file": ("open('/etc/passwd').read()\n", "runtime_error"),
    "sys_exit": ("import sys\nsys.exit(0)\n", "runtime_error"),
    "builtin_exit": ("exit()\n", "runtime_error"),
    "eval": ("eval('1')\n", "runtime_error"),
    "dunder_import": ("__import__('os')\n", "runtime_error"),
    "empty_workplane": ("import cadquery as cq\nresult = cq.Workplane('XY')\n", "invalid_solid"),
    "sketch_2d_only": ("import cadquery as cq\nresult = cq.Workplane('XY').rect(1,1)\n", "invalid_solid"),
    "selected_face": ("import cadquery as cq\nresult = cq.Workplane('XY').rect(1,1).extrude(1).faces('>Z')\n", "invalid_solid"),
    "solid_plus_face": (
        "import cadquery as cq\nb = cq.Workplane('XY').box(1,1,1).val()\nf = cq.Face.makePlane(1,1)\nresult = cq.Compound.makeCompound([b, f])\n",
        "invalid_solid",
    ),
    "syntax_error": ("def (:\n", "syntax_error"),
    "memory_bomb": ("x=[]\nwhile True: x.append(bytearray(10**7))\n", "memory"),
    "no_result": ("import cadquery as cq\nr = cq.Workplane('XY').box(1,1,1)\n", "no_result"),
    "wrong_type": ("result = 42\n", "invalid_solid"),
    "huge_output": ("print('x' * 10**8)\nresult = None\n", "no_result"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_adversarial(name):
    code, expected = CASES[name]
    res = run_program(code, FAST)
    assert res.status == expected, (res.status, res.error)
    if expected == "ok":
        assert res.volume > 0 and res.meshes


def test_box_volume_and_solids():
    res = run_program("import cadquery as cq\nresult = cq.Workplane('XY').box(1,2,3)\n", FAST)
    assert res.n_solids == 1 and abs(res.volume - 6.0) < 1e-9
