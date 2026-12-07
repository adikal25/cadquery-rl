"""Eval runner: generations (MLX) → verifier → metrics with bootstrap CIs and per-sample JSONL.

pass@1 uses one greedy attempt per prompt. pass@k uses k independent samples at --temp.
Generations are checkpointed incrementally to generations.jsonl and (by default) run in
fresh subprocess chunks (--chunk-size) so Metal memory is reclaimed between chunks.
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
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import nullcontext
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


def generate(
    model,
    tok,
    prompts: list[str],
    k: int,
    temp: float,
    max_tokens: int,
    batch: int,
    on_batch_complete: Callable[[list[tuple[int, list[dict]]], float], None] | None = None,
) -> list[list[dict]]:
    """k completions per prompt: greedy when k == 1 and temp == 0, else sampled at temp."""
    import mlx.core as mx
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import make_sampler

    from cadrl.mlx_common import prompt_tokens

    toks = [prompt_tokens(tok, p) for p in prompts]
    flat = [t for t in toks for _ in range(k)]
    sampler = make_sampler(temp=temp)
    outs = []
    emitted = 0
    # Recreate the generator between groups to bound the lifetime of Metal resources.
    for start in range(0, len(flat), batch):
        t0 = time.time()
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
        assert res.token_ids is not None and res.logprobs is not None
        for text, ids, lps in zip(res.texts, res.token_ids, res.logprobs, strict=True):
            outs.append({"text": text, "n_tokens": len(ids), "mean_logprob": float(np.mean(lps)) if lps else None, "truncated": len(ids) >= max_tokens})
        mx.clear_cache()
        dt = time.time() - t0
        ready = len(outs) // k
        if on_batch_complete is not None and ready > emitted:
            newly_done = [(idx, outs[idx * k : (idx + 1) * k]) for idx in range(emitted, ready)]
            on_batch_complete(newly_done, dt)
            emitted = ready
        print(f"Generated {len(outs)}/{len(flat)} completions (k={k})", flush=True)
    return [outs[i * k : (i + 1) * k] for i in range(len(prompts))]


def _expected_attempts(k: int) -> int:
    return 1 if k == 1 else 1 + k


def _gen_meta(args: argparse.Namespace) -> dict:
    return {
        "split": args.split,
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_file": args.adapter_file,
        "k": args.k,
        "temp": args.temp,
        "max_tokens": args.max_tokens,
    }


def _load_cached_generations(out: Path, meta: dict, resume: bool) -> dict[str, dict]:
    cache_path = out / "generations.jsonl"
    meta_path = out / "generations_meta.json"
    if not resume:
        cache_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        return {}
    if meta_path.exists():
        existing = json.loads(meta_path.read_text())
        if existing != meta:
            raise SystemExit(
                f"Existing generation cache at {cache_path} has different config ({existing} != {meta}); "
                "use a different --name or pass --no-resume."
            )
    elif cache_path.exists():
        raise SystemExit(
            f"Existing generation cache at {cache_path} is missing {meta_path.name}; "
            "use a different --name or pass --no-resume."
        )
    if not cache_path.exists():
        return {}
    expected = _expected_attempts(meta["k"])
    cached: dict[str, dict] = {}
    for line in cache_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and "row_id" in rec and len(rec.get("attempts", [])) == expected:
            cached[rec["row_id"]] = rec
    return cached


def _append_cached_generations(out: Path, meta: dict, records: list[dict]) -> None:
    meta_path = out / "generations_meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    with (out / "generations.jsonl").open("a") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
        f.flush()


def _stage_adapter(adapter: Path | None, adapter_file: str | None):
    if adapter is None or not adapter_file:
        return nullcontext(adapter)

    class _Staged:
        def __enter__(self) -> Path:
            self._tmp = tempfile.TemporaryDirectory(prefix="cadrl_adapter_")
            tmp = Path(self._tmp.name)
            shutil.copy(adapter / "adapter_config.json", tmp)
            shutil.copy(adapter / adapter_file, tmp / "adapters.safetensors")
            return tmp

        def __exit__(self, *exc) -> None:
            self._tmp.cleanup()

    return _Staged()


def _generate_rows_in_process(rows: list[dict], args: argparse.Namespace, out: Path, meta: dict) -> None:
    if not rows:
        return
    import mlx.core as mx

    from cadrl.mlx_common import load

    with _stage_adapter(args.adapter, args.adapter_file) as adapter:
        loaded = load(args.model, adapter)
        model, tok = loaded[0], loaded[1]

    prompts = [r["prompt"] for r in rows]
    if args.k == 1:

        def _flush(done: list[tuple[int, list[dict]]], dt: float) -> None:
            per_s = dt / max(len(done), 1)
            records = [{"row_id": rows[idx]["row_id"], "attempts": attempts, "gen_seconds": per_s} for idx, attempts in done]
            _append_cached_generations(out, meta, records)

        generate(model, tok, prompts, 1, 0.0, args.max_tokens, args.batch, on_batch_complete=_flush)
    else:
        t0 = time.time()
        greedy = generate(model, tok, prompts, 1, 0.0, args.max_tokens, args.batch)
        sampled = generate(model, tok, prompts, args.k, args.temp, args.max_tokens, args.batch)
        per_s = (time.time() - t0) / max(len(rows), 1)
        records = [
            {"row_id": r["row_id"], "attempts": g + s, "gen_seconds": per_s}
            for r, g, s in zip(rows, greedy, sampled, strict=True)
        ]
        _append_cached_generations(out, meta, records)

    del model
    mx.clear_cache()


def _run_chunk_subprocess(chunk_ids: list[str], args: argparse.Namespace) -> None:
    with tempfile.NamedTemporaryFile("w", prefix="cadrl_chunk_", suffix=".json", delete=False) as tf:
        json.dump(chunk_ids, tf)
        ids_file = Path(tf.name)
    try:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "cadrl.eval.run_eval",
            "--name",
            args.name,
            "--split",
            args.split,
            "--data-dir",
            str(args.data_dir),
            "--model",
            args.model,
            "--k",
            str(args.k),
            "--temp",
            str(args.temp),
            "--max-tokens",
            str(args.max_tokens),
            "--batch",
            str(args.batch),
            "--workers",
            str(args.workers),
            "--chunk-size",
            "0",
            "--_gen-only",
            "--_chunk-ids-file",
            str(ids_file),
        ]
        if args.final:
            cmd.append("--final")
        if args.adapter is not None:
            cmd.extend(["--adapter", str(args.adapter)])
        if args.adapter_file:
            cmd.extend(["--adapter-file", args.adapter_file])
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        subprocess.run(cmd, check=True)
    finally:
        ids_file.unlink(missing_ok=True)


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
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="prompts per fresh generation subprocess to reclaim Metal memory (0 disables chunking)",
    )
    ap.add_argument("--no-resume", action="store_true", help="ignore any cached generations.jsonl and regenerate from scratch")
    ap.add_argument("--_gen-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--_chunk-ids-file", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("--batch must be at least 1")
    if args.chunk_size < 0:
        ap.error("--chunk-size must be >= 0")

    rows = load_split(args.data_dir, args.split, args.final)[: args.limit]
    out = Path("runs/eval") / f"{args.name}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    meta = _gen_meta(args)

    if args._gen_only:
        cached = _load_cached_generations(out, meta, resume=True)
        target_ids = set(json.loads(args._chunk_ids_file.read_text())) if args._chunk_ids_file else {r["row_id"] for r in rows}
        pending = [r for r in rows if r["row_id"] in target_ids and r["row_id"] not in cached]
        _generate_rows_in_process(pending, args, out, meta)
        return

    cached = _load_cached_generations(out, meta, resume=not args.no_resume)
    pending = [r for r in rows if r["row_id"] not in cached]
    if cached:
        print(f"Resuming {args.name}_{args.split}: {len(cached)}/{len(rows)} prompts cached, {len(pending)} remaining", flush=True)

    if pending:
        if args.chunk_size > 0 and len(pending) > args.chunk_size:
            total_chunks = math.ceil(len(pending) / args.chunk_size)
            for idx, start in enumerate(range(0, len(pending), args.chunk_size), start=1):
                chunk = pending[start : start + args.chunk_size]
                print(
                    f"Chunk {idx}/{total_chunks}: generating {len(chunk)} prompts "
                    f"({len(rows) - len(pending) + start}/{len(rows)} cached so far)",
                    flush=True,
                )
                _run_chunk_subprocess([r["row_id"] for r in chunk], args)
        else:
            _generate_rows_in_process(pending, args, out, meta)

    cached = _load_cached_generations(out, meta, resume=True)
    missing = [r["row_id"] for r in rows if r["row_id"] not in cached]
    if missing:
        raise RuntimeError(f"Missing {len(missing)} cached generations after generation phase (first: {missing[:5]})")

    gens = [cached[r["row_id"]]["attempts"] for r in rows]
    t_gen = sum(float(cached[r["row_id"]].get("gen_seconds", 0.0)) for r in rows)

    t_ver_start = time.time()
    verifier = Verifier(args.data_dir / "refs")
    flat = [(g["text"], r["row_id"]) for r, gs in zip(rows, gens, strict=True) for g in gs]
    flat_scores = verifier.score_many(flat, workers=args.workers)
    per = len(gens[0])
    scores = [flat_scores[i * per : (i + 1) * per] for i in range(len(rows))]
    t_ver = time.time() - t_ver_start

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
