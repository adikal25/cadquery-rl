"""Sandboxed execution of untrusted CadQuery programs.

Each program runs in its own child forked from a forkserver that has cadquery preloaded.
The child gets a fresh empty temp dir as cwd, an import allowlist, no ``open``, a CPU and
file-size rlimit. The parent enforces a wall-clock timeout and an RSS ceiling, killing the
child's process group with SIGKILL. There is no address-space rlimit: macOS ignores it, and on
Linux OCCT's threads reserve enough virtual memory that a 2 GB cap killed valid programs, so
the RSS ceiling is the one memory limit on every platform. The child never sees reference geometry: it returns only its own mesh.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any

import numpy as np
import psutil

ALLOWED_IMPORTS = frozenset({"cadquery", "math", "numpy", "typing", "OCP"})


@dataclass(frozen=True)
class Limits:
    timeout_s: float = 30.0
    memory_mb: int = 2048
    max_triangles: int = 2_000_000
    linear_tol_frac: float = 1e-3  # tessellation tolerance as a fraction of the bbox diagonal
    angular_tol: float = 0.1


@dataclass
class ExecResult:
    """Outcome of running one program. ``status == "ok"`` means a strictly valid solid."""

    status: str
    error: str = ""
    # One (vertices float64 [n,3], triangles int64 [m,3]) mesh per solid.
    meshes: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    volume: float = 0.0
    bbox: tuple[float, float, float, float, float, float] | None = None
    n_solids: int = 0
    elapsed_s: float = 0.0

    @property
    def valid(self) -> bool:
        return self.status == "ok"


def _configure_occt() -> None:
    """Pin OCCT to a single thread before cadquery is imported (avoids fork-after-thread hangs)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MMGT_OPT", "0")


def _preload() -> None:
    _configure_occt()
    import cadquery  # noqa: F401
    from OCP.BOPAlgo import BOPAlgo_Options

    BOPAlgo_Options.SetParallelMode_s(False)


def _restricted_builtins() -> dict[str, Any]:
    import builtins

    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if level != 0 or root not in ALLOWED_IMPORTS:
            raise ImportError(f"import of '{name}' is not allowed")
        return real_import(name, globals, locals, fromlist, level)

    safe = dict(vars(builtins))
    for banned in ("open", "input", "breakpoint", "exit", "quit", "help", "compile", "exec", "eval", "memoryview"):
        safe.pop(banned, None)
    safe["__import__"] = guarded_import
    return safe


def _shape_of(obj: Any):
    """Turn a ``result`` value into a single cadquery Shape, or raise ValueError."""
    import cadquery as cq

    if isinstance(obj, cq.Workplane):
        vals = obj.vals()
        if not vals:
            raise ValueError("result Workplane is empty")
        shapes = [v for v in vals if isinstance(v, cq.Shape)]
        if len(shapes) != len(vals):
            raise ValueError("result stack holds non-shape objects")
        return shapes[0] if len(shapes) == 1 else cq.Compound.makeCompound(shapes)
    if isinstance(obj, cq.Assembly):
        raise ValueError("result is an Assembly")
    if isinstance(obj, cq.Shape):
        return obj
    raise ValueError(f"result has unsupported type {type(obj).__name__}")


def _strict_check(shape) -> list:
    """Strict validity. Returns the solids or raises ValueError with a reason."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Iterator

    def stray(s) -> bool:
        t = s.ShapeType()
        if t == TopAbs_SOLID:
            return False
        if t in (TopAbs_COMPOUND, TopAbs_COMPSOLID):
            it = TopoDS_Iterator(s)
            while it.More():
                if stray(it.Value()):
                    return True
                it.Next()
            return False
        return True  # shell / face / wire / edge / vertex at top level

    if stray(shape.wrapped):
        raise ValueError("stray non-solid geometry (2D faces, wires or shells)")
    solids = shape.Solids()
    if not solids:
        raise ValueError("no solids")
    if not BRepCheck_Analyzer(shape.wrapped).IsValid():
        raise ValueError("invalid B-Rep")
    for s in solids:
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_OUT

        vol = s.Volume()
        if not vol > 0:
            raise ValueError(f"non-positive solid volume {vol:.3g}")
        bb = s.BoundingBox()
        far = gp_Pnt(bb.xmax + bb.DiagonalLength + 1.0, bb.ymax + 1.0, bb.zmax + 1.0)
        clf = BRepClass3d_SolidClassifier(s.wrapped, far, 1e-7)
        if clf.State() != TopAbs_OUT:
            raise ValueError("inverted solid (exterior point classified inside)")
    return solids


def _tessellate(solid, lin_tol: float, ang_tol: float) -> tuple[np.ndarray, np.ndarray]:
    from OCP.BRepMesh import BRepMesh_IncrementalMesh

    BRepMesh_IncrementalMesh(solid.wrapped, lin_tol, True, ang_tol, False)  # serial meshing
    verts, tris = solid.tessellate(lin_tol, ang_tol)
    v = np.array([(p.x, p.y, p.z) for p in verts], dtype=np.float64).reshape(-1, 3)
    t = np.array(tris, dtype=np.int64).reshape(-1, 3)
    return v, t


def _child(conn: Connection, code: str, limits: Limits) -> None:
    import io
    import resource
    import sys
    import tempfile

    import shutil

    os.setpgid(0, 0)
    workdir = tempfile.mkdtemp(prefix="cadrl_")  # before RLIMIT_FSIZE, which blocks the probe file
    cpu = int(limits.timeout_s) + 2
    for res, val in (
        (resource.RLIMIT_CPU, (cpu, cpu)),
        (resource.RLIMIT_FSIZE, (0, 0)),
        (resource.RLIMIT_CORE, (0, 0)),
    ):
        try:
            resource.setrlimit(res, val)
        except (ValueError, OSError):
            pass
    os.chdir(workdir)
    sys.stdout = sys.stderr = io.StringIO()

    out: dict[str, Any]
    try:
        ns: dict[str, Any] = {"__builtins__": _restricted_builtins(), "__name__": "__cadrl__", "show_object": lambda *a, **k: None}
        try:
            exec(compile(code, "<program>", "exec"), ns)
        except SyntaxError as e:
            raise _Fail("syntax_error", str(e)) from None
        except BaseException as e:  # includes SystemExit / KeyboardInterrupt from the program
            raise _Fail("runtime_error", f"{type(e).__name__}: {e}") from None
        if "result" not in ns or ns["result"] is None:
            raise _Fail("no_result", "program did not assign `result`")
        try:
            shape = _shape_of(ns["result"])
            solids = _strict_check(shape)
        except ValueError as e:
            raise _Fail("invalid_solid", str(e)) from None
        bb = shape.BoundingBox()
        lin_tol = max(limits.linear_tol_frac * bb.DiagonalLength, 1e-6)
        meshes = [_tessellate(s, lin_tol, limits.angular_tol) for s in solids]
        n_tri = sum(len(t) for _, t in meshes)
        if n_tri == 0:
            raise _Fail("invalid_solid", "empty tessellation")
        if n_tri > limits.max_triangles:
            raise _Fail("too_large", f"{n_tri} triangles")
        out = dict(
            status="ok",
            meshes=meshes,
            volume=float(sum(s.Volume() for s in solids)),
            bbox=(bb.xmin, bb.ymin, bb.zmin, bb.xmax, bb.ymax, bb.zmax),
            n_solids=len(solids),
        )
    except _Fail as f:
        out = dict(status=f.status, error=f.msg[:500])
    except BaseException as e:
        out = dict(status="verifier_error", error=f"{type(e).__name__}: {e}"[:500])
    try:
        conn.send(out)
    finally:
        conn.close()
        shutil.rmtree(workdir, ignore_errors=True)
        os._exit(0)


class _Fail(Exception):
    def __init__(self, status: str, msg: str):
        super().__init__(msg)
        self.status, self.msg = status, msg


_CTX: Any = None


def _context():
    global _CTX
    if _CTX is None:
        _configure_occt()
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["cadrl._preload"])
        _CTX = ctx
    return _CTX


def run_program(code: str, limits: Limits = Limits()) -> ExecResult:
    """Execute one program in a fresh sandboxed child and return its (validated) geometry."""
    ctx = _context()
    t0 = time.monotonic()
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(send, code, limits), daemon=True)
    proc.start()
    send.close()
    payload: dict[str, Any] | None = None
    status, err = "", ""
    try:
        ps = psutil.Process(proc.pid)
    except psutil.Error:
        ps = None
    # The first start waits for the forkserver to import CadQuery before
    # the child exists. Charge execution time only once it can run.
    deadline = time.monotonic() + limits.timeout_s
    while True:
        if recv.poll(0.05):
            try:
                payload = recv.recv()
            except (EOFError, OSError):
                status, err = "crashed", "child exited without a result"
            break
        if not proc.is_alive():
            if recv.poll(0):
                continue
            status, err = "crashed", f"child exited with code {proc.exitcode}"
            break
        if time.monotonic() > deadline:
            status, err = "timeout", f"exceeded {limits.timeout_s:.0f}s"
            break
        if ps is not None:
            try:
                if ps.memory_info().rss > limits.memory_mb * 2**20:
                    status, err = "memory", f"exceeded {limits.memory_mb} MB"
                    break
            except psutil.Error:
                pass
    _kill(proc)
    recv.close()
    elapsed = time.monotonic() - t0
    if payload is None:
        return ExecResult(status=status, error=err, elapsed_s=elapsed)
    return ExecResult(
        status=payload["status"],
        error=payload.get("error", ""),
        meshes=payload.get("meshes", []),
        volume=payload.get("volume", 0.0),
        bbox=payload.get("bbox"),
        n_solids=payload.get("n_solids", 0),
        elapsed_s=elapsed,
    )


def _kill(proc) -> None:
    if proc.pid is not None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    proc.join(timeout=5)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=5)
    proc.close()

