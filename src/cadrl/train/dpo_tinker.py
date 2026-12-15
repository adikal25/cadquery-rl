"""DPO on Tinker from the imported SFT checkpoint, with pairs scored by the local verifier.

Three stages share one ``--out`` directory and each resumes from what is already there:

  sample  Shuffle ``post.jsonl`` with ``--seed`` and take ``--n-prompts`` prompts (default 640).
          Sample ``--group-size`` completions each (default 8, temperature 1.0) from the frozen
          SFT weights and score every completion with the verifier. 640 × 8 = 5,120 verifier
          calls, the same as GRPO's step-20 checkpoint. Writes ``rollouts.jsonl`` (one line per
          prompt) and ``sample_summary.json``.
  pairs   Best-vs-worst pair per prompt with reward gap >= ``--min-margin`` (default 0.05: two
          programs building the same solid differ by up to ~0.011 from Chamfer sampling noise).
          The frozen SFT model's summed completion log-probs are computed with a forward pass on
          a training client at the starting weights, so the first DPO step sees exactly zero
          drift (sampler log-probs differ slightly from trainer log-probs). No verifier calls,
          so re-running with another margin is free. Writes ``pairs.jsonl``, ``pair_stats.json``.
  train   Sigmoid DPO loss (``cadrl.rl.preference.dpo_loss``) through ``forward_backward_custom``,
          linear warmup then cosine decay to lr/10. Writes ``metrics.jsonl`` per step and
          ``checkpoints.jsonl`` (tinker:// paths, gitignored). Evaluate a saved sampler with
          ``scripts/eval_tinker_dev.py``.

    TINKER_SFT_INIT=tinker://... python -m cadrl.train.dpo_tinker sample --out runs/dpo_tinker/run1
    TINKER_SFT_INIT=tinker://... python -m cadrl.train.dpo_tinker pairs  --out runs/dpo_tinker/run1
    TINKER_SFT_INIT=tinker://... python -m cadrl.train.dpo_tinker train  --out runs/dpo_tinker/run1

Verify resume: run ``train --max-steps 4``, then ``train --max-steps 8`` on the same ``--out``,
and compare steps 5–8 of ``metrics.jsonl`` with an uninterrupted ``--max-steps 8`` run in a copy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from cadrl.rl.preference import (
    datum_arrays,
    dpo_loss,
    load_pairs,
    save_pairs,
    select_pair,
)
from cadrl.rl.signal import VerifierBudget

BASE_MODEL = "Qwen/Qwen3.5-4B"
RENDERER = "qwen3_5_disable_thinking"
IMPORTED_SFT_ENV = "TINKER_SFT_INIT"  # private tinker:// path, kept out of git
PASS_IOU = 0.70


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _append(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _write_config(out: Path, stage: str, args: argparse.Namespace) -> None:
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ("init", "func")}
    (out / f"config_{stage}.json").write_text(json.dumps({**cfg, "base_model": BASE_MODEL, "renderer": RENDERER}, indent=2) + "\n")


def _training_client(init: str | None):
    import tinker

    if not init:
        raise SystemExit(f"no starting weights: pass --init or set ${IMPORTED_SFT_ENV}")
    sc = tinker.ServiceClient()
    return sc, sc.create_training_client_from_state(init).result()


def _datum(prompt_ids: list[int], completion_ids: list[int]):
    from tinker import types

    inp, tgt, w = datum_arrays(prompt_ids, completion_ids)
    return types.Datum(
        model_input=types.ModelInput.from_ints(inp),
        loss_fn_inputs={"target_tokens": np.array(tgt, dtype=np.int64), "weights": np.array(w, dtype=np.float32)},
    ), np.array(w, dtype=np.float32)


def sample(args: argparse.Namespace) -> None:
    from tinker import types
    from tinker_cookbook import renderers

    from cadrl.mlx_common import prompt_tokens
    from cadrl.verifier import Verifier

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    _write_config(out, "sample", args)
    rows = _jsonl(args.train_split)
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    chosen = [rows[i] for i in order[: args.n_prompts]]

    path = out / "rollouts.jsonl"
    done = {g["row_id"] for g in _jsonl(path)}
    budget = VerifierBudget(args.n_prompts * args.group_size)
    budget.charge(len(done) * args.group_size)
    todo = [r for r in chosen if r["row_id"] not in done]
    print(f"{len(done)} prompts already sampled, {len(todo)} to go; budget {budget.state()}", flush=True)

    _, tc = _training_client(args.init)
    tok = tc.get_tokenizer()
    renderer = renderers.get_renderer(RENDERER, tok)
    sampler = tc.save_weights_and_get_sampling_client(name="dpo-sft-init").result()
    sp = types.SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature, top_p=1.0, top_k=-1, stop=renderer.get_stop_sequences())
    verifier = Verifier(args.refs)
    pool = ThreadPoolExecutor(args.workers)

    for start in range(0, len(todo), args.chunk):
        t0 = time.time()
        batch = todo[start : start + args.chunk]
        budget.charge(len(batch) * args.group_size)
        prompt_ids = [prompt_tokens(tok, r["prompt"]) for r in batch]
        futs = [sampler.sample(prompt=types.ModelInput.from_ints(p), num_samples=args.group_size, sampling_params=sp) for p in prompt_ids]
        for r, p, f in zip(batch, prompt_ids, futs, strict=True):
            seqs = f.result().sequences
            texts = []
            for s in seqs:
                msg, _ = renderer.parse_response(s.tokens)
                texts.append(renderers.get_text_content(msg))
            scores = [sf.result() for sf in [pool.submit(verifier.score_completion, t, r["row_id"]) for t in texts]]
            comps = [
                {"tokens": list(s.tokens), "text": t, "stop_reason": str(s.stop_reason), "n_tokens": len(s.tokens), "mean_logprob": float(np.mean(s.logprobs)), **json.loads(sc.to_json())}
                for s, t, sc in zip(seqs, texts, scores, strict=True)
            ]
            _append(path, {"row_id": r["row_id"], "prompt_ids": p, "completions": comps})
        print(f"sampled {start + len(batch)}/{len(todo)} prompts in {time.time() - t0:.0f}s; verifier calls {budget.used}", flush=True)

    groups = _jsonl(path)
    rewards = [[c["reward"] for c in g["completions"]] for g in groups]
    summary = {
        "n_prompts": len(groups),
        "verifier_calls": sum(len(g["completions"]) for g in groups),
        "rollout_pass_rate": float(np.mean([c["valid"] and c["iou"] >= PASS_IOU for g in groups for c in g["completions"]])),
        "rollout_valid_rate": float(np.mean([c["valid"] for g in groups for c in g["completions"]])),
        "zero_variance_group_frac": float(np.mean([max(r) == min(r) for r in rewards])),
        "all_invalid_group_frac": float(np.mean([not any(c["valid"] for c in g["completions"]) for g in groups])),
        "truncated_frac": float(np.mean([c["stop_reason"] == "length" for g in groups for c in g["completions"]])),
    }
    (out / "sample_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def pairs(args: argparse.Namespace) -> None:
    out: Path = args.out
    _write_config(out, "pairs", args)
    groups = _jsonl(out / "rollouts.jsonl")
    if not groups:
        raise SystemExit(f"no rollouts in {out}; run the sample stage first")
    selected = [p for g in groups if (p := select_pair(g, args.min_margin)) is not None]
    too_long = [p for p in selected if len(p.prompt_ids) + max(len(p.chosen_ids), len(p.rejected_ids)) > args.max_length]
    kept = [p for p in selected if p not in too_long]

    _, tc = _training_client(args.init)
    for start in range(0, len(kept), args.batch):
        chunk = kept[start : start + args.batch]
        built = [_datum(p.prompt_ids, ids) for p in chunk for ids in (p.chosen_ids, p.rejected_ids)]
        res = tc.forward([d for d, _ in built], "cross_entropy").result()
        sums = [float(o["logprobs"].to_numpy() @ w) for o, (_, w) in zip(res.loss_fn_outputs, built, strict=True)]
        for i, p in enumerate(chunk):
            p.ref_chosen_logp, p.ref_rejected_logp = sums[2 * i], sums[2 * i + 1]
        print(f"reference log-probs {start + len(chunk)}/{len(kept)}", flush=True)
    save_pairs(out / "pairs.jsonl", kept)

    margins = np.array([p.margin for p in kept]) if kept else np.array([np.nan])
    stats = {
        "min_margin": args.min_margin,
        "n_prompts_sampled": len(groups),
        "verifier_calls": sum(len(g["completions"]) for g in groups),
        "n_pairs_total": len(kept),
        "n_dropped_too_long": len(too_long),
        "n_valid_vs_valid": sum(p.kind == "valid_vs_valid" for p in kept),
        "n_valid_vs_invalid": sum(p.kind == "valid_vs_invalid" for p in kept),
        "no_pair_prompt_frac": 1 - len(selected) / len(groups),
        "margin_mean": float(margins.mean()),
        "margin_median": float(np.median(margins)),
        "train_tokens_per_epoch": sum(p.n_tokens for p in kept),
    }
    (out / "pair_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))


def _lr(step: int, total: int, peak: float, warmup: int) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return peak / 10 + (peak - peak / 10) * 0.5 * (1 + math.cos(math.pi * t))


def _dpo_loss_fn(weights: list[np.ndarray], ref_chosen: list[float], ref_rejected: list[float], beta: float):
    """Custom loss for ``forward_backward_custom`` on datums interleaved chosen, rejected, ...

    Tinker passes per-target-token policy log-probs; the weights mask them to the completion.
    """

    def loss_fn(data, logprobs_list):
        import torch

        sums = torch.stack([torch.dot(lp.float(), torch.from_numpy(w)) for lp, w in zip(logprobs_list, weights, strict=True)])
        pi_c, pi_r = sums[0::2], sums[1::2]
        rc, rr = torch.tensor(ref_chosen), torch.tensor(ref_rejected)
        loss, z = dpo_loss(torch, pi_c, pi_r, rc, rr, beta)
        return loss, {
            "dpo_loss": loss.item(),
            "accuracy": (z > 0).float().mean().item(),
            "margin": z.mean().item(),
            "chosen_drift": (pi_c - rc).mean().item(),
            "rejected_drift": (pi_r - rr).mean().item(),
        }

    return loss_fn


def train(args: argparse.Namespace) -> None:
    import tinker
    from tinker import types

    out: Path = args.out
    recs = load_pairs(out / "pairs.jsonl")
    if not recs or any(p.ref_chosen_logp is None or p.ref_rejected_logp is None for p in recs):
        raise SystemExit("pairs.jsonl is missing or lacks reference log-probs; run the pairs stage")
    steps_per_epoch = len(recs) // args.pairs_per_step
    if steps_per_epoch == 0:
        raise SystemExit(f"{len(recs)} pairs is fewer than --pairs-per-step {args.pairs_per_step}")
    total = int(steps_per_epoch * args.epochs)
    if args.max_steps is not None:
        total = min(total, args.max_steps)
    full_total = int(steps_per_epoch * args.epochs)  # LR schedule always spans the full run, so resume is exact
    warmup = max(1, int(args.warmup_frac * full_total))

    ckpts = _jsonl(out / "checkpoints.jsonl")
    sc = tinker.ServiceClient()
    if ckpts:
        tc = sc.create_training_client_from_state_with_optimizer(ckpts[-1]["state_path"]).result()
        start, train_tokens = ckpts[-1]["step"], ckpts[-1]["train_tokens"]
        print(f"resuming at step {start}", flush=True)
    else:
        _write_config(out, "train", args)
        _, tc = _training_client(args.init)
        start, train_tokens = 0, 0
    if start >= total:
        print(f"already at step {start} of {total}; nothing to do", flush=True)
        return
    ttl = int(args.ttl_days * 86400)

    def save(step: int, final: bool = False) -> None:
        name = "final" if final else f"step{step:05d}"
        state = tc.save_state(name, ttl_seconds=None if final else ttl).result().path
        sampler = tc.save_weights_for_sampler(name, ttl_seconds=None if final else ttl).result().path
        _append(out / "checkpoints.jsonl", {"step": step, "state_path": state, "sampler_path": sampler, "train_tokens": train_tokens, "time": time.time()})
        print(f"saved {name}", flush=True)

    for step in range(start, total):
        t0 = time.time()
        epoch, idx = divmod(step, steps_per_epoch)
        order = list(range(len(recs)))
        random.Random(args.seed + epoch).shuffle(order)
        batch = [recs[i] for i in order[idx * args.pairs_per_step : (idx + 1) * args.pairs_per_step]]
        built = [_datum(p.prompt_ids, ids) for p in batch for ids in (p.chosen_ids, p.rejected_ids)]
        loss_fn = _dpo_loss_fn([w for _, w in built], [p.ref_chosen_logp for p in batch], [p.ref_rejected_logp for p in batch], args.beta)

        lr = _lr(step, full_total, args.lr, warmup)
        fb = tc.forward_backward_custom([d for d, _ in built], loss_fn)
        op = tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=0.0))
        fb_res, _ = fb.result(), op.result()
        train_tokens += sum(p.n_tokens for p in batch)
        metrics = {"step": step, "epoch": epoch, "lr": lr, **fb_res.metrics, "train_tokens": train_tokens, "time/step_s": time.time() - t0}
        _append(out / "metrics.jsonl", metrics)
        print(json.dumps({k: float(f"{v:.4g}") if isinstance(v, float) else v for k, v in metrics.items()}), flush=True)
        if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < total:
            save(step + 1)
    save(total, final=total == full_total)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--init", default=os.environ.get(IMPORTED_SFT_ENV), help=f"tinker:// SFT weights; default ${IMPORTED_SFT_ENV}")
    common.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("sample", parents=[common])
    s.add_argument("--train-split", type=Path, default=Path("data/splits/post.jsonl"))
    s.add_argument("--refs", type=Path, default=Path("data/refs"))
    s.add_argument("--n-prompts", type=int, default=640, help="640 × 8 = 5,120 verifier calls, GRPO step 20's spend")
    s.add_argument("--group-size", type=int, default=8)
    s.add_argument("--temperature", type=float, default=1.0)
    s.add_argument("--max-tokens", type=int, default=1536)
    s.add_argument("--chunk", type=int, default=32, help="prompts submitted to the sampler at once")
    s.add_argument("--workers", type=int, default=10, help="concurrent verifier sandboxes")
    s.set_defaults(func=sample)

    p = sub.add_parser("pairs", parents=[common])
    p.add_argument("--min-margin", type=float, default=0.05)
    p.add_argument("--max-length", type=int, default=2048, help="drop pairs whose prompt + completion exceeds this")
    p.add_argument("--batch", type=int, default=16, help="pairs per reference forward call")
    p.set_defaults(func=pairs)

    t = sub.add_parser("train", parents=[common])
    t.add_argument("--beta", type=float, default=0.1)
    t.add_argument("--lr", type=float, default=5e-6, help="handoff range 5e-6 to 2e-5; GRPO used 2e-5")
    t.add_argument("--pairs-per-step", type=int, default=16)
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--warmup-frac", type=float, default=0.1)
    t.add_argument("--max-steps", type=int, default=None, help="stop early; the LR schedule still spans the full run")
    t.add_argument("--save-every", type=int, default=10)
    t.add_argument("--ttl-days", type=float, default=30.0)
    t.set_defaults(func=train)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
