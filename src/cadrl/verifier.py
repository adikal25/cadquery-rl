"""Verifier: program → sandbox → validity → IoU / Chamfer → reward."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import manifold3d as m3d
import numpy as np

from cadrl.geometry import (
    MeshError,
    RewardConfig,
    bbox_diag,
    chamfer_cadcoder,
    chamfer_normalized,
    hybrid_reward,
    surface_points,
    to_manifold,
    volume_iou,
)
from cadrl.program import extract_program
from cadrl.sandbox import Limits, run_program


@dataclass
class Reference:
    row_id: str
    manifold: m3d.Manifold
    points: np.ndarray
    diag: float

    @classmethod
    def load(cls, path: Path) -> Reference:
        z = np.load(path)
        meshes = [(z[f"v{i}"], z[f"t{i}"]) for i in range(int(z["n_solids"]))]
        return cls(row_id=str(z["row_id"]), manifold=to_manifold(meshes), points=z["points"], diag=float(z["diag"]))


@dataclass
class Score:
    status: str  # ok | parse_error | syntax_error | runtime_error | no_result | invalid_solid | timeout | memory | crashed | too_large | mesh_error | verifier_error
    valid: bool
    iou: float
    d: float | None  # normalized unsquared CD (valid only)
    cd_cadcoder: float | None
    reward: float
    error: str = ""
    elapsed_s: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self))


class Verifier:
    def __init__(self, ref_dir: Path, limits: Limits = Limits(), reward: RewardConfig = RewardConfig()):
        self.ref_dir = Path(ref_dir)
        self.limits = limits
        self.reward_cfg = reward
        self._cache: dict[str, Reference] = {}

    def reference(self, row_id: str) -> Reference:
        if row_id not in self._cache:
            self._cache[row_id] = Reference.load(self.ref_dir / f"{row_id}.npz")
        return self._cache[row_id]

    def score_completion(self, completion: str, row_id: str) -> Score:
        code = extract_program(completion)
        if code is None:
            return Score("parse_error", False, 0.0, None, None, 0.0, "no program found")
        return self.score_program(code, row_id)

    def score_program(self, code: str, row_id: str) -> Score:
        ref = self.reference(row_id)
        res = run_program(code, self.limits)
        if not res.valid:
            return Score(res.status, False, 0.0, None, None, 0.0, res.error, res.elapsed_s)
        try:
            gen = to_manifold(res.meshes)
        except MeshError as e:
            return Score("mesh_error", False, 0.0, None, None, 0.0, str(e), res.elapsed_s)
        iou = volume_iou(gen, ref.manifold)
        pts = surface_points(res.meshes)
        d = chamfer_normalized(pts, ref.points, ref.diag)
        cdc = chamfer_cadcoder(pts, ref.points)
        r = hybrid_reward(True, iou, d, self.reward_cfg)
        return Score("ok", True, iou, d, cdc, r, "", res.elapsed_s)

    def score_many(self, items: list[tuple[str, str]], workers: int = 8) -> list[Score]:
        """Score (completion, row_id) pairs concurrently; each runs in its own sandboxed child."""
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda it: self.score_completion(*it), items))


def save_reference(path: Path, row_id: str, meshes: list[tuple[np.ndarray, np.ndarray]], **meta) -> dict:
    """Cache a reference solid: per-solid meshes, fixed-seed surface points, diag."""
    pts = surface_points(meshes)
    diag = bbox_diag(np.concatenate([v for v, _ in meshes]))
    arrays = {f"v{i}": v for i, (v, _) in enumerate(meshes)} | {f"t{i}": t for i, (_, t) in enumerate(meshes)}
    np.savez_compressed(path, row_id=row_id, n_solids=len(meshes), points=pts, diag=diag, **arrays, **{k: str(v) for k, v in meta.items()})
    return {"diag": diag}
