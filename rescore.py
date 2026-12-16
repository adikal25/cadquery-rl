"""Re-run the saved dev programs through the CAD verifier and compare with the saved scores.

    uv run --locked --no-editable python rescore.py

Downloads the dev reference solids (no login needed) from a pinned revision of the public dataset,
executes every saved program in the sandbox, measures its geometry again, and exits with an error
if a validity, pass or IoU value differs from the saved one. No model is called. The default covers
the three models in the report's main table; ``--all`` covers every evaluated checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import snapshot_download

from cadrl.verifier import Score, Verifier

ROOT = Path(__file__).resolve().parent
DATASET = "adikal-25/cadquery-rl-data"
REVISION = "2c6702d836757f26d3455a1002070291f2f485be"
PASS_IOU, STRICT_IOU = 0.70, 0.90

DPO_EVAL, GRPO_EVAL = ROOT / "runs/eval/dpo_run1b_dev_full", ROOT / "runs/eval/grpo_dev_full"
MAIN = {
    "SFT": DPO_EVAL / "sft.jsonl",
    "DPO step 20": DPO_EVAL / "dpo_step20.jsonl",
    "GRPO step 20": GRPO_EVAL / "step20.jsonl",
}
OTHERS = {
    "DPO step 10": DPO_EVAL / "dpo_step10.jsonl",
    "DPO step 30": DPO_EVAL / "dpo_step30.jsonl",
    "DPO step 38": DPO_EVAL / "dpo_step38.jsonl",
    "GRPO step 30": GRPO_EVAL / "step30.jsonl",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def download_references(row_ids: list[str]) -> Path:
    local = snapshot_download(DATASET, repo_type="dataset", revision=REVISION, allow_patterns=[f"refs/{i}.npz" for i in row_ids])
    return Path(local) / "refs"


def score_all(verifier: Verifier, items: list[tuple[str, str]], workers: int) -> dict[tuple[str, str], Score]:
    """Score each distinct (row id, completion) once; models often share an output."""
    scores = {}
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(verifier.score_completion, text, row_id): (row_id, text) for row_id, text in items}
        for n, future in enumerate(as_completed(futures), 1):
            scores[futures[future]] = future.result()
            if n % 100 == 0 or n == len(futures):
                print(f"  {n}/{len(futures)} programs", flush=True)
    return scores


def mismatch(saved: dict, new: Score, tolerance: float) -> str | None:
    same_pass = all((saved["valid"] and saved["iou"] >= t) == (new.valid and new.iou >= t) for t in (PASS_IOU, STRICT_IOU))
    if saved["valid"] == new.valid and same_pass and abs(saved["iou"] - new.iou) <= tolerance:
        return None
    return f"saved {saved['status']} IoU {saved['iou']:.4f}, now {new.status} IoU {new.iou:.4f} {new.error}".rstrip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="also re-score the other four evaluated checkpoints")
    ap.add_argument("--refs", type=Path, help="use local reference solids instead of downloading them")
    ap.add_argument("--workers", type=int, default=4, help="programs to run at once")
    ap.add_argument("--tolerance", type=float, default=1e-3, help="largest accepted IoU difference")
    args = ap.parse_args()

    evals = {name: read_jsonl(path) for name, path in (MAIN | OTHERS if args.all else MAIN).items()}
    row_ids = sorted({r["row_id"] for rows in evals.values() for r in rows})
    print(f"Loading {len(row_ids)} reference solids", flush=True)
    refs = args.refs or download_references(row_ids)

    items = sorted({(r["row_id"], r["text"]) for rows in evals.values() for r in rows})
    print(f"Re-running {len(items)} distinct programs for {len(evals)} models", flush=True)
    scores = score_all(Verifier(refs), items, args.workers)

    print(f"\n{'model':<14}{'pass':>11}{'strict':>8}{'valid':>7}{'mean IoU':>10}{'max IoU diff':>14}{'mismatches':>12}")
    problems = []
    for name, rows in evals.items():
        new = [scores[r["row_id"], r["text"]] for r in rows]
        bad = [(r["row_id"], m) for r, s in zip(rows, new, strict=True) if (m := mismatch(r, s, args.tolerance))]
        problems += [f"{name} {row_id}: {m}" for row_id, m in bad]
        n_pass, n_strict = (sum(s.valid and s.iou >= t for s in new) for t in (PASS_IOU, STRICT_IOU))
        diff = max(abs(r["iou"] - s.iou) for r, s in zip(rows, new, strict=True))
        print(f"{name:<14}{f'{n_pass}/{len(rows)}':>11}{n_strict:>8}{sum(s.valid for s in new):>7}{sum(s.iou for s in new) / len(new):>10.4f}{diff:>14.1e}{len(bad):>12}")
    if problems:
        print("\nDiffers from the saved scores:\n" + "\n".join(problems))
        sys.exit(1)
    print("\nAll saved scores reproduced.")


if __name__ == "__main__":
    main()
