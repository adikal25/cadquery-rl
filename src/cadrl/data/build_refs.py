"""Phase 2: execute every supplied CadQuery answer and cache valid references.

Writes ``data/refs/<row_id>.npz`` for each valid reference and ``data/refs_manifest.jsonl``
with one line per row (status, drop reason, geometry summary, provenance).

Usage: uv run python -m cadrl.data.build_refs [--limit N] [--workers 10]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cadquery
import numpy as np

from cadrl.data.dataset import DATASET_REVISION, load_samples
from cadrl.geometry import MeshError, to_manifold
from cadrl.program import normalize_reference, normalized_code_hash
from cadrl.sandbox import Limits, run_program
from cadrl.verifier import save_reference

_NUM = r"([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
_AX = r"(?:length|width|height)"
# "<axis>[ and <axis>] <up to 40 non-digit chars, no other axis word> <number>"
_AXIS_FIRST = re.compile(rf"\b({_AX})(?:\s+and\s+({_AX}))?\b((?:(?!{_AX})[^0-9]){{0,40}}?){_NUM}", re.I)
# "<number> [units] in <axis>[ and <axis>]"
_NUM_FIRST = re.compile(rf"{_NUM}\s*(?:units?\s+)?in\s+({_AX})(?:\s+and\s+({_AX}))?\b", re.I)
_PART_SENTENCE = re.compile(r"\b(?:height|diameter)\b[^.]*\d|\d[^.]*\b(?:height|diameter)\b", re.I)


def _sentences(prompt: str) -> list[str]:
    return re.split(r"(?<=[.;])\s+(?=[A-Z])", prompt)


def stated_dims(prompt: str) -> list[tuple[float, float, float]]:
    """Sentence-level (length, width, height) triples stated in a prompt."""
    triples = []
    for sent in _sentences(prompt):
        found: dict[str, float] = {}
        for m in _NUM_FIRST.finditer(sent):
            for ax in (m.group(2), m.group(3)):
                if ax:
                    found.setdefault(ax.lower(), float(m.group(1)))
        for m in _AXIS_FIRST.finditer(sent):
            for ax in (m.group(1), m.group(2)):
                if ax:
                    found.setdefault(ax.lower(), float(m.group(4)))
        if len(found) == 3:
            triples.append((found["length"], found["width"], found["height"]))
    return triples


def n_part_sentences(prompt: str) -> int:
    """Sentences that state a height or diameter: a proxy for how many parts are described."""
    return sum(bool(_PART_SENTENCE.search(s)) for s in _sentences(prompt))


def bbox_check(
    bbox_extent: np.ndarray, triples: list[tuple[float, float, float]], single_part: bool, rel_tol: float = 0.05
) -> tuple[str, float]:
    """Compare executed bbox with stated dims (axis order is not reliable, so compare sorted).

    Single-part prompts must match the last stated triple; multi-part prompts must have every
    part fit inside the overall bbox. Returns (verdict, worst relative error).
    """
    if not triples:
        return "unstated", float("nan")
    ext = np.sort(bbox_extent)
    scale = float(ext.max())
    distinct = {tuple(np.round(t, 6)) for t in triples}
    if single_part and len(distinct) == 1:
        err = float(np.abs(np.sort(triples[-1]) - ext).max() / scale)
        return ("match" if err <= rel_tol else "mismatch"), err
    worst = max(float(np.max(np.sort(t) - ext) / scale) for t in triples)
    return ("fits" if worst <= rel_tol else "mismatch"), worst


def _count_extrudes(code: str) -> int:
    return len(re.findall(r"\.extrude\(", code))


def process(sample, out_dir: Path, limits: Limits) -> dict:
    code = normalize_reference(sample.answer)
    rec = {
        "row_id": sample.row_id,
        "model_path": sample.model_path,
        "code_sha": hashlib.sha256(code.encode()).hexdigest()[:16],
        "code_norm_hash": normalized_code_hash(code),
        "code_chars": len(code),
        "n_extrudes": _count_extrudes(code),
    }
    res = run_program(code, limits)
    rec |= {"exec_status": res.status, "exec_error": res.error, "elapsed_s": round(res.elapsed_s, 3)}
    if not res.valid:
        return rec | {"keep": False, "drop_reason": f"exec:{res.status}"}
    try:
        man = to_manifold(res.meshes)
    except MeshError as e:
        return rec | {"keep": False, "drop_reason": "mesh_not_manifold", "exec_error": str(e)}
    lo, hi = np.array(res.bbox[:3]), np.array(res.bbox[3:])
    triples = stated_dims(sample.prompt)
    single = len({tuple(np.round(t, 6)) for t in triples}) <= 1 and n_part_sentences(sample.prompt) <= 1
    verdict, err = bbox_check(hi - lo, triples, single_part=single)
    rec |= {
        "n_solids": res.n_solids,
        "brep_volume": res.volume,
        "mesh_volume": man.volume(),
        "bbox": list(res.bbox),
        "dims_verdict": verdict,
        "dims_err": None if np.isnan(err) else round(err, 5),
    }
    if abs(man.volume() - res.volume) > 0.02 * res.volume:
        return rec | {"keep": False, "drop_reason": "mesh_volume_disagrees_with_brep"}
    if verdict == "mismatch":
        return rec | {"keep": False, "drop_reason": "bbox_disagrees_with_prompt"}
    save_reference(
        out_dir / f"{sample.row_id}.npz",
        sample.row_id,
        res.meshes,
        dataset_revision=DATASET_REVISION,
        cadquery_version=cadquery.__version__,
        code_sha=rec["code_sha"],
    )
    return rec | {"keep": True, "drop_reason": None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    samples = load_samples(args.data_dir / "raw" / "cad_data_train_high.json")[: args.limit]
    out_dir = args.data_dir / "refs"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.data_dir / "refs_manifest.jsonl"
    limits = Limits(timeout_s=60, memory_mb=4096)

    t0 = time.time()
    n_keep = 0
    with ThreadPoolExecutor(args.workers) as ex, manifest.open("w") as f:
        for i, rec in enumerate(ex.map(lambda s: process(s, out_dir, limits), samples), 1):
            f.write(json.dumps(rec) + "\n")
            n_keep += rec["keep"]
            if i % 250 == 0 or i == len(samples):
                print(f"{i}/{len(samples)} kept={n_keep} {i / (time.time() - t0):.1f} rows/s", flush=True)


if __name__ == "__main__":
    main()
