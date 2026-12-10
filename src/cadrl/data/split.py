"""Phase 2: deduplicate kept references and write disjoint, stratified splits.

Dedup levels: exact ``model_path`` (unique by construction), normalized code hash, then
geometric clusters (CAD-Coder unit-box squared CD < 3e-4 among shapes with similar extents
and volume). Whole clusters go into one split. Strata: code-length tertile × extrude count.

Writes ``data/splits/{sft,post,dev,test}.jsonl`` and ``data/splits/test_manifest.json``.

Usage: uv run python -m cadrl.data.split
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cadrl.data.dataset import DATASET_REVISION, load_samples
from cadrl.geometry import chamfer_cadcoder
from cadrl.program import normalize_reference

GEOM_CD_THRESHOLD = 3e-4  # squared unit-box CD (not ×10³)
TARGETS = {"sft": 4800, "post": 2000, "dev": 450, "test": 900}
SEED = 20261202


class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def geometric_pairs(recs: list[dict], ref_dir: Path) -> list[tuple[str, str, float]]:
    """Candidate pairs with near-equal sorted extents and volume, confirmed by unit-box CD."""
    feats = []
    for r in recs:
        b = np.array(r["bbox"])
        ext = np.sort(b[3:] - b[:3])
        # Scale-free shape signature: extent ratios and volume fill fraction.
        feats.append([*np.log(ext[:2] / ext[2] + 1e-9), np.log(r["brep_volume"] / np.prod(ext) + 1e-9)])
    feats = np.array(feats)
    tree = cKDTree(feats)
    cand = tree.query_pairs(r=0.03)
    pts: dict[str, np.ndarray] = {}

    def points(rid: str) -> np.ndarray:
        if rid not in pts:
            pts[rid] = np.load(ref_dir / f"{rid}.npz")["points"]
        return pts[rid]

    out = []
    for i, j in cand:
        a, b = recs[i]["row_id"], recs[j]["row_id"]
        cd = chamfer_cadcoder(points(a), points(b)) / 1e3
        if cd < GEOM_CD_THRESHOLD:
            out.append((a, b, cd))
    return out


def assign_splits(groups: dict[str, list[str]], stratum_of_group: dict[str, str], n_total: int) -> dict[str, str]:
    """Greedy stratified assignment of whole groups, filling each stratum toward target fractions."""
    frac = {k: v / sum(TARGETS.values()) for k, v in TARGETS.items()}
    rng = random.Random(SEED)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for g in groups:
        by_stratum[stratum_of_group[g]].append(g)
    assignment: dict[str, str] = {}
    for stratum in sorted(by_stratum):
        gs = sorted(by_stratum[stratum])
        rng.shuffle(gs)
        gs.sort(key=lambda g: -len(groups[g]))  # place big clusters first (stable after shuffle)
        n_stratum = sum(len(groups[g]) for g in gs)
        filled = Counter()
        for g in gs:
            split = max(frac, key=lambda k: frac[k] * n_stratum - filled[k])
            filled[split] += len(groups[g])
            for rid in groups[g]:
                assignment[rid] = split
    return assignment


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()
    d = args.data_dir

    recs = [json.loads(line) for line in (d / "refs_manifest.jsonl").open()]
    kept = [r for r in recs if r["keep"]]
    samples = {s.row_id: s for s in load_samples(d / "raw" / "cad_data_train_high.json")}
    print(f"rows={len(recs)} kept={len(kept)} dropped={len(recs) - len(kept)}")
    print("drop reasons:", dict(Counter(r["drop_reason"] for r in recs if not r["keep"])))

    uf = UnionFind([r["row_id"] for r in kept])
    by_hash: dict[str, list[str]] = defaultdict(list)
    for r in kept:
        by_hash[r["code_norm_hash"]].append(r["row_id"])
    n_code = 0
    for ids in by_hash.values():
        for x in ids[1:]:
            uf.union(ids[0], x)
            n_code += 1
    pairs = geometric_pairs(kept, d / "refs")
    for a, b, _ in pairs:
        uf.union(a, b)
    groups: dict[str, list[str]] = defaultdict(list)
    for r in kept:
        groups[uf.find(r["row_id"])].append(r["row_id"])
    sizes = Counter(len(v) for v in groups.values())
    print(f"code-hash dups={n_code} geometric pairs={len(pairs)} clusters={len(groups)} size histogram={dict(sorted(sizes.items())[:10])}")

    rec_by_id = {r["row_id"]: r for r in kept}
    tertiles = np.quantile([r["code_chars"] for r in kept], [1 / 3, 2 / 3])

    def stratum(rid: str) -> str:
        r = rec_by_id[rid]
        length = int(np.searchsorted(tertiles, r["code_chars"]))
        ext = min(r["n_extrudes"], 3)
        return f"len{length}_ext{ext}"

    # A cluster's stratum is its representative's (smallest row_id).
    strat_of_group = {g: stratum(min(ids)) for g, ids in groups.items()}
    assignment = assign_splits(groups, strat_of_group, len(kept))

    out = d / "splits"
    out.mkdir(exist_ok=True)
    rows_by_split: dict[str, list[dict]] = defaultdict(list)
    for rid in sorted(assignment):
        s = samples[rid]
        r = rec_by_id[rid]
        rows_by_split[assignment[rid]].append(
            {
                "row_id": rid,
                "prompt": s.prompt,
                "answer": normalize_reference(s.answer),
                "cluster": uf.find(rid),
                "stratum": stratum(rid),
                "code_sha": r["code_sha"],
            }
        )
    for split, rows in rows_by_split.items():
        with (out / f"{split}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{split}: {len(rows)} rows, strata={dict(sorted(Counter(r['stratum'] for r in rows).items()))}")

    # Disjointness checks.
    cl = {k: {r["cluster"] for r in v} for k, v in rows_by_split.items()}
    for a in cl:
        for b in cl:
            assert a >= b or not (cl[a] & cl[b]), f"cluster leak between {a} and {b}"

    test = rows_by_split["test"]
    lines = [f"{r['row_id']}\t{r['code_sha']}" for r in test]
    manifest = {
        "dataset_revision": DATASET_REVISION,
        "n": len(test),
        "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest(),
        "row_ids": [r["row_id"] for r in test],
    }
    (out / "test_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("test manifest sha256:", manifest["sha256"])


if __name__ == "__main__":
    main()
