"""Geometry metrics: volumetric IoU (manifold3d), Chamfer distances and the training reward."""

from __future__ import annotations

import math
from dataclasses import dataclass

import manifold3d as m3d
import numpy as np
import trimesh
from scipy.spatial import cKDTree

N_SURFACE_POINTS = 4096
SURFACE_SEED = 0


class MeshError(ValueError):
    pass


def to_manifold(meshes: list[tuple[np.ndarray, np.ndarray]]) -> m3d.Manifold:
    """Build one manifold from per-solid triangle meshes (union of solids)."""
    parts = []
    for v, t in meshes:
        mesh = m3d.Mesh(vert_properties=np.ascontiguousarray(v, dtype=np.float32), tri_verts=np.ascontiguousarray(t, dtype=np.uint32))
        mesh.merge()  # weld coincident vertices along face seams
        man = m3d.Manifold(mesh)
        if man.status() != m3d.Error.NoError:
            raise MeshError(f"manifold3d rejected mesh: {man.status()}")
        parts.append(man)
    if not parts:
        raise MeshError("no meshes")
    return parts[0] if len(parts) == 1 else m3d.Manifold.batch_boolean(parts, m3d.OpType.Add)


def volume_iou(a: m3d.Manifold, b: m3d.Manifold) -> float:
    inter = (a ^ b).volume()
    union = a.volume() + b.volume() - inter
    return float(inter / union) if union > 0 else 0.0


def surface_points(meshes: list[tuple[np.ndarray, np.ndarray]], n: int = N_SURFACE_POINTS, seed: int = SURFACE_SEED) -> np.ndarray:
    """Fixed-seed area-uniform surface samples over all solids."""
    v = np.concatenate([m[0] for m in meshes])
    offs = np.cumsum([0] + [len(m[0]) for m in meshes[:-1]])
    t = np.concatenate([m[1] + o for m, o in zip(meshes, offs, strict=True)])
    tm = trimesh.Trimesh(vertices=v, faces=t, process=False)
    pts, _ = trimesh.sample.sample_surface(tm, n, seed=seed)
    return np.asarray(pts, dtype=np.float64)


def _nn(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbour distances a→b and b→a."""
    return cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]


def bbox_diag(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts.max(0) - pts.min(0)))


def chamfer_normalized(gen_pts: np.ndarray, ref_pts: np.ndarray, diag_gt: float) -> float:
    """Unsquared symmetric mean Euclidean Chamfer distance divided by the reference bbox diagonal."""
    d_ab, d_ba = _nn(gen_pts, ref_pts)
    return float(0.5 * (d_ab.mean() + d_ba.mean()) / diag_gt)


def chamfer_cadcoder(gen_pts: np.ndarray, ref_pts: np.ndarray) -> float:
    """CAD-Coder style CD ×10³: squared, two-direction summed, each shape scaled to a unit box."""

    def unit(p: np.ndarray) -> np.ndarray:
        lo, hi = p.min(0), p.max(0)
        return (p - (lo + hi) / 2) / max(float((hi - lo).max()), 1e-12)

    d_ab, d_ba = _nn(unit(gen_pts), unit(ref_pts))
    return float(((d_ab**2).mean() + (d_ba**2).mean()) * 1e3)


@dataclass(frozen=True)
class RewardConfig:
    beta: float = 7.0
    w_valid: float = 0.10
    w_iou: float = 0.70
    w_cd: float = 0.20


def hybrid_reward(valid: bool, iou: float, d: float, cfg: RewardConfig = RewardConfig()) -> float:
    """0 for invalid; 0.10 + 0.70·IoU + 0.20·exp(-β·d) for a valid solid."""
    if not valid:
        return 0.0
    return cfg.w_valid + cfg.w_iou * iou + cfg.w_cd * math.exp(-cfg.beta * d)


def calibrate_beta(d_valid: list[float]) -> float:
    """β = clip(ln 2 / median(d_valid), 3, 15), set once on the Phase 4 pilot."""
    return float(np.clip(math.log(2) / float(np.median(d_valid)), 3.0, 15.0))
