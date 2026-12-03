"""Eval runner: generations (MLX) → verifier → metrics with bootstrap CIs and per-sample JSONL.

pass@1 uses one greedy attempt per prompt. pass@k uses k independent samples at --temp.
The locked test split runs only with --final, after its hash manifest checks out.

Usage:
  uv run python -m cadrl.eval.run_eval --split dev --name base
  uv run python -m cadrl.eval.run_eval --split dev --name sft-0588 --adapter runs/sft --adapter-file 0001176_adapters.safetensors --k 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from cadrl.verifier import Score, Verifier

PASS_IOU, STRICT_IOU = 0.70, 0.90


def load_split(data_dir: Path, split: str, final: bool) -> list[dict]:
    rows = [json.loads(line) for line in (data_dir / "splits" / f"{split}.jsonl").open()]
    if split == "test":
        if not final:
            raise SystemExit("refusing to evaluate the locked test split without --final")
        man = json.loads((data_dir / "splits" / "test_manifest.json").read_text())
        digest = hashlib.sha256("\n".join(f"{r['row_id']}\t{r['code_sha']}" for r in rows).encode()).hexdigest()
        if digest != man["sha256"]:
            raise SystemExit("test split does not match its hash manifest")
    return rows


def bootstrap_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows: list[dict], scores: list[list[Score]]) -> dict:
    first = [s[0] for s in scores]
    passed = np.array([s.valid and s.iou >= PASS_IOU for s in first], dtype=float)
    strict = np.array([s.valid and s.iou >= STRICT_IOU for s in first], dtype=float)
    valid = np.array([s.valid for s in first], dtype=float)
    iou = np.array([s.iou for s in first])
    d_valid = [s.d for s in first if s.valid and s.d is not None]
    cdc_valid = [s.cd_cadcoder for s in first if s.valid and s.cd_cadcoder is not None]
    out = {
        "n_prompts": len(rows),
        "pass@1": passed.mean(),
        "pass@1_ci95": bootstrap_ci(passed),
        "strict_pass@1": strict.mean(),
        "strict_pass@1_ci95": bootstrap_ci(strict),
        "valid_solid_rate": valid.mean(),
        "mean_iou": iou.mean(),
        "median_d_valid": float(np.median(d_valid)) if d_valid else None,
        "median_cd_cadcoder_x1e3_valid": float(np.median(cdc_valid)) if cdc_valid else None,
        "mean_reward": float(np.mean([s.reward for s in first])),
        "status_counts": {k: int(v) for k, v in zip(*np.unique([s.status for s in first], return_counts=True), strict=True)},
    }
    k = len(scores[0])
    if k > 1:
        out[f"pass@{k}"] = float(np.mean([any(s.valid and s.iou >= PASS_IOU for s in ss) for ss in scores]))
        out[f"strict_pass@{k}"] = float(np.mean([any(s.valid and s.iou >= STRICT_IOU for s in ss) for ss in scores]))
    return {k: (float(v) if isinstance(v, np.floating) else v) for k, v in out.items()}


def generate(model, tok, prompts: list[str], k: int, temp: float, max_tokens: int, batch: int) -> list[list[dict]]:
    """k completions per prompt: greedy when k == 1 and temp == 0, else sampled at temp."""
    import mlx.core as mx
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from cadrl.mlx_common import prompt_tokens

    toks = [prompt_tokens(tok, p) for p in prompts]
    flat = [t for t in toks for _ in range(k)]
    sampler = make_sampler(temp=temp)
    outs = []
    # Recreate the generator between groups to bound the lifetime of Metal resources.
    for start in range(0, len(flat), batch):
        group = flat[start : start + batch]
        res = batch_generate(
            model,
            tok,
            group,
            max_tokens=max_tokens,
            sampler=sampler,
            completion_batch_size=batch,
            return_token_ids=True,
            return_logprobs=True,
        )
        for text, ids, lps in zip(res.texts, res.token_ids, res.logprobs, strict=True):
            outs.append({"text": text, "n_tokens": len(ids), "mean_logprob": float(np.mean(lps)) if lps else None, "truncated": len(ids) >= max_tokens})
        mx.clear_cache()
        print(f"Generated {len(outs)}/{len(flat)} completions (k={k})", flush=True)
    return [outs[i * k : (i + 1) * k] for i in range(len(prompts))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--model", default="data/models/Qwen3.5-4B")
    ap.add_argument("--adapter", type=Path, default=None, help="adapter dir (with adapter_config.json)")
    ap.add_argument("--adapter-file", default=None, help="checkpoint file inside --adapter (default adapters.safetensors)")
    ap.add_argument("--k", type=int, default=1, help="also sample k attempts per prompt for pass@k")
    ap.add_argument("--temp", type=float, default=1.0, help="temperature for the pass@k samples")
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("--batch must be at least 1")

    rows = load_split(args.data_dir, args.split, args.final)[: args.limit]
    out = Path("runs/eval") / f"{args.name}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    from cadrl.mlx_common import load

    adapter = args.adapter
    if adapter is not None and args.adapter_file:
        # mlx_lm.load expects adapters.safetensors; stage the chosen checkpoint in a temp dir.
        tmp = Path(tempfile.mkdtemp(prefix="cadrl_adapter_"))
        shutil.copy(adapter / "adapter_config.json", tmp)
        shutil.copy(adapter / args.adapter_file, tmp / "adapters.safetensors")
        adapter = tmp
    model, tok = load(args.model, adapter)

    t0 = time.time()
    prompts = [r["prompt"] for r in rows]
    gens = generate(model, tok, prompts, 1, 0.0, args.max_tokens, args.batch)
    if args.k > 1:
        sampled = generate(model, tok, prompts, args.k, args.temp, args.max_tokens, args.batch)
        gens = [g + s for g, s in zip(gens, sampled, strict=True)]
    t_gen = time.time() - t0

    verifier = Verifier(args.data_dir / "refs")
    flat = [(g["text"], r["row_id"]) for r, gs in zip(rows, gens, strict=True) for g in gs]
    flat_scores = verifier.score_many(flat, workers=args.workers)
    per = len(gens[0])
    scores = [flat_scores[i * per : (i + 1) * per] for i in range(len(rows))]
    t_ver = time.time() - t0 - t_gen

    # pass@1 is the greedy attempt; pass@k uses the k sampled attempts only.
    metrics = summarize(rows, [[s[0]] for s in scores])
    if args.k > 1:
        km = summarize(rows, [s[1:] for s in scores])
        metrics |= {f"pass@{args.k}": km[f"pass@{args.k}"], f"strict_pass@{args.k}": km[f"strict_pass@{args.k}"], f"sampled_pass@1_t{args.temp}": km["pass@1"]}
        lps = [g["mean_logprob"] for gs in gens for g in gs[1:] if g["mean_logprob"] is not None]
        metrics[f"mean_token_nll_t{args.temp}"] = -float(np.mean(lps))
    metrics |= {
        "name": args.name,
        "split": args.split,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_file": args.adapter_file,
        "decoding": {"pass@1": "greedy", "pass@k_temp": args.temp, "k": args.k, "max_tokens": args.max_tokens},
        "truncated_rate": float(np.mean([gs[0]["truncated"] for gs in gens])),
        "mean_completion_tokens": float(np.mean([gs[0]["n_tokens"] for gs in gens])),
        "gen_minutes": t_gen / 60,
        "verify_minutes": t_ver / 60,
        "verifier_calls": len(flat),
    }
    with (out / "samples.jsonl").open("w") as f:
        for r, gs, ss in zip(rows, gens, scores, strict=True):
            for j, (g, s) in enumerate(zip(gs, ss, strict=True)):
                f.write(json.dumps({"row_id": r["row_id"], "attempt": j, **g, **json.loads(s.to_json())}) + "\n")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else x))
    print(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
