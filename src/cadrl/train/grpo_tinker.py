"""GRPO on Tinker from the imported SFT checkpoint, with the reward computed by the local verifier.

Per step: sample ``group_size`` completions for each of ``batch_prompts`` post-SFT prompts from the
current policy (temperature 1.0), score each with the CadQuery verifier (hybrid reward), set each
completion's advantage to its reward minus its group mean (no std scaling), drop groups whose
advantages are all zero, and take one Tinker ``ppo`` step (clipped ratio, bounds 0.8/1.2, token
losses summed). Rollouts are refreshed every step, so the policy stays on-policy up to
sampler/trainer numerics.

Every scored completion counts toward the verifier budget, including parse failures and tied groups.
Logs go to ``<out>/metrics.jsonl`` (per step) and ``<out>/rollouts.jsonl`` (per completion); resumable
state is in ``<out>/checkpoints.jsonl``. Re-running with the same ``--out`` resumes from the last state.

    TINKER_SFT_INIT=tinker://... python -m cadrl.train.grpo_tinker --out runs/grpo_tinker/run1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BASE_MODEL = "Qwen/Qwen3.5-4B"
RENDERER = "qwen3_5_disable_thinking"
# Starting weights (the imported SFT adapter) come from the environment so private tinker:// paths stay out of git.
IMPORTED_SFT_ENV = "TINKER_SFT_INIT"
PASS_IOU, STRICT_IOU = 0.70, 0.90


def _load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _append(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _last_checkpoint(out: Path) -> dict | None:
    p = out / "checkpoints.jsonl"
    if not p.exists():
        return None
    recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return recs[-1] if recs else None


def _decode(renderer, tokens: list[int]) -> str:
    from tinker_cookbook import renderers

    msg, _ = renderer.parse_response(tokens)
    return renderers.get_text_content(msg)


def evaluate(sampler, renderer, tok, verifier, rows: list[dict], max_tokens: int, workers: int) -> dict:
    """Greedy pass@1 on ``rows`` with the eval protocol (IoU >= 0.70 on a valid solid)."""
    from tinker import types

    from cadrl.mlx_common import prompt_tokens

    sp = types.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=renderer.get_stop_sequences(), seed=0)
    futs = [sampler.sample(prompt=types.ModelInput.from_ints(prompt_tokens(tok, r["prompt"])), num_samples=1, sampling_params=sp) for r in rows]
    texts = [_decode(renderer, f.result().sequences[0].tokens) for f in futs]
    scores = verifier.score_many([(t, r["row_id"]) for t, r in zip(texts, rows)], workers=workers)
    return {
        "eval/n": len(rows),
        "eval/pass@1": float(np.mean([s.valid and s.iou >= PASS_IOU for s in scores])),
        "eval/strict_pass@1": float(np.mean([s.valid and s.iou >= STRICT_IOU for s in scores])),
        "eval/valid_rate": float(np.mean([s.valid for s in scores])),
        "eval/mean_iou": float(np.mean([s.iou for s in scores])),
        "eval/mean_reward": float(np.mean([s.reward for s in scores])),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", default=os.environ.get(IMPORTED_SFT_ENV), help=f"tinker:// weights to start from (fresh optimizer); default ${IMPORTED_SFT_ENV}")
    ap.add_argument("--train-split", type=Path, default=Path("data/splits/post.jsonl"))
    ap.add_argument("--eval-split", type=Path, default=Path("data/splits/dev.jsonl"))
    ap.add_argument("--refs", type=Path, default=Path("data/refs"))
    ap.add_argument("--batch-prompts", type=int, default=32)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=1.0, help="passes over the train split")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--clip-low", type=float, default=0.8)
    ap.add_argument("--clip-high", type=float, default=1.2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=100, help="first N dev prompts for the periodic greedy eval")
    ap.add_argument("--workers", type=int, default=10, help="concurrent verifier sandboxes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ttl-days", type=float, default=30.0, help="TTL of periodic checkpoints (final never expires)")
    args = ap.parse_args()

    import tinker
    from tinker import types
    from tinker_cookbook import renderers

    from cadrl.mlx_common import prompt_tokens
    from cadrl.verifier import Verifier

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    train_rows = _load_rows(args.train_split)
    eval_rows = _load_rows(args.eval_split)[: args.eval_n]
    steps_per_epoch = len(train_rows) // args.batch_prompts
    total_steps = int(steps_per_epoch * args.epochs)
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    sc = tinker.ServiceClient()
    ckpt = _last_checkpoint(out)
    if ckpt is None:
        if not args.init:
            raise SystemExit(f"no starting weights: pass --init or set ${IMPORTED_SFT_ENV}")
        (out / "config.json").write_text(json.dumps({**vars(args), "out": str(out), "train_split": str(args.train_split),
                                                     "eval_split": str(args.eval_split), "refs": str(args.refs),
                                                     "base_model": BASE_MODEL, "renderer": RENDERER,
                                                     "loss_fn": "ppo", "advantage": "reward - group mean",
                                                     "total_steps": total_steps}, indent=2) + "\n")
        tc = sc.create_training_client_from_state(args.init)
        start, verifier_calls, train_tokens = 0, 0, 0
    else:
        tc = sc.create_training_client_from_state_with_optimizer(ckpt["state_path"])
        start, verifier_calls, train_tokens = ckpt["step"], ckpt["verifier_calls"], ckpt["train_tokens"]
        print(f"resuming at step {start} from {ckpt['state_path']}", flush=True)

    tok = tc.get_tokenizer()
    renderer = renderers.get_renderer(RENDERER, tok)
    verifier = Verifier(args.refs)
    adam = types.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=0.0)
    loss_cfg = {"clip_low_threshold": args.clip_low, "clip_high_threshold": args.clip_high}
    sp = types.SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature, top_p=1.0, top_k=-1,
                              stop=renderer.get_stop_sequences())
    ttl = int(args.ttl_days * 86400)

    def save(step: int, final: bool = False) -> None:
        name = "final" if final else f"step{step:05d}"
        state = tc.save_state(name, ttl_seconds=None if final else ttl).result().path
        sampler = tc.save_weights_for_sampler(name, ttl_seconds=None if final else ttl).result().path
        _append(out / "checkpoints.jsonl", {"step": step, "state_path": state, "sampler_path": sampler,
                                            "verifier_calls": verifier_calls, "train_tokens": train_tokens,
                                            "time": time.time()})
        print(f"saved {name}: {state}", flush=True)

    pool = ThreadPoolExecutor(args.workers)
    for step in range(start, total_steps):
        t0 = time.time()
        epoch, idx = divmod(step, steps_per_epoch)
        order = list(range(len(train_rows)))
        random.Random(args.seed + epoch).shuffle(order)
        batch = [train_rows[i] for i in order[idx * args.batch_prompts : (idx + 1) * args.batch_prompts]]

        sampler = tc.save_weights_and_get_sampling_client()
        metrics: dict = {"step": step, "epoch": epoch}
        if args.eval_every and step % args.eval_every == 0:
            metrics.update(evaluate(sampler, renderer, tok, verifier, eval_rows, args.max_tokens, args.workers))
        prompts = [types.ModelInput.from_ints(prompt_tokens(tok, r["prompt"])) for r in batch]
        futs = [sampler.sample(prompt=p, num_samples=args.group_size, sampling_params=sp) for p in prompts]

        # Score each group as soon as its samples arrive.
        groups = []
        for r, p, f in zip(batch, prompts, futs):
            seqs = f.result().sequences
            texts = [_decode(renderer, s.tokens) for s in seqs]
            groups.append((r, p, seqs, texts, [pool.submit(verifier.score_completion, t, r["row_id"]) for t in texts]))
        t_sample = time.time() - t0

        datums, ob_lens, group_stats, rollouts = [], [], [], []
        for r, p, seqs, texts, sfuts in groups:
            scores = [sf.result() for sf in sfuts]
            verifier_calls += len(scores)
            rewards = np.array([s.reward for s in scores])
            adv = rewards - rewards.mean()
            group_stats.append({"reward_std": float(rewards.std()), "zero_var": bool(np.all(adv == 0))})
            for s, seq, text, a in zip(scores, seqs, texts, adv):
                rollouts.append({"step": step, "row_id": r["row_id"], "reward": s.reward, "adv": float(a), "status": s.status,
                                 "valid": s.valid, "iou": s.iou, "d": s.d, "n_tokens": len(seq.tokens),
                                 "stop_reason": str(seq.stop_reason), "mean_logprob": float(np.mean(seq.logprobs)), "text": text})
            if np.all(adv == 0):
                continue
            ob_len = p.length - 1
            for seq, a in zip(seqs, adv):
                toks, lps = list(seq.tokens), list(seq.logprobs)
                model_input = p.append(types.EncodedTextChunk(tokens=toks[:-1]))
                n = model_input.length
                ob_lens.append(ob_len)
                datums.append(types.Datum(model_input=model_input, loss_fn_inputs={
                    "target_tokens": np.array([0] * ob_len + toks, dtype=np.int64),
                    "logprobs": np.array([0.0] * ob_len + lps, dtype=np.float32),
                    "advantages": np.array([0.0] * ob_len + [float(a)] * (n - ob_len), dtype=np.float32),
                }))

        clip_frac, ratio_mean = None, None
        if datums:
            fb = tc.forward_backward(datums, loss_fn="ppo", loss_fn_config=loss_cfg)
            op = tc.optim_step(adam)
            fb_res, _ = fb.result(), op.result()
            ratios = []
            for d, o, ob_len in zip(datums, fb_res.loss_fn_outputs, ob_lens):
                new = o["logprobs"].to_numpy()[ob_len:]
                old = d.loss_fn_inputs["logprobs"].to_numpy()[ob_len:]
                ratios.append(np.exp(new - old))
            ratios = np.concatenate(ratios)
            clip_frac = float(np.mean((ratios < args.clip_low) | (ratios > args.clip_high)))
            ratio_mean = float(ratios.mean())
            train_tokens += int(sum(d.model_input.length for d in datums))
            # Tinker's ppo_* metrics include prompt positions (sampling logprob padded to 0), so only
            # the loss is kept; clip_frac / ratio_mean below are over completion tokens only.
            metrics["train/loss_sum"] = fb_res.metrics.get("loss:sum")

        rw = np.array([x["reward"] for x in rollouts])
        metrics.update({
            "reward/mean": float(rw.mean()),
            "rollout/valid_rate": float(np.mean([x["valid"] for x in rollouts])),
            "rollout/mean_iou": float(np.mean([x["iou"] for x in rollouts])),
            "rollout/pass_rate": float(np.mean([x["valid"] and x["iou"] >= PASS_IOU for x in rollouts])),
            "rollout/zero_var_group_frac": float(np.mean([g["zero_var"] for g in group_stats])),
            "rollout/mean_group_reward_std": float(np.mean([g["reward_std"] for g in group_stats])),
            "rollout/mean_tokens": float(np.mean([x["n_tokens"] for x in rollouts])),
            "rollout/truncated_frac": float(np.mean([x["stop_reason"] == "length" for x in rollouts])),
            "rollout/entropy_proxy": float(-np.mean([x["mean_logprob"] for x in rollouts])),  # mean NLL of sampled tokens
            "train/n_datums": len(datums), "train/clip_frac": clip_frac, "train/ratio_mean": ratio_mean,
            "budget/verifier_calls": verifier_calls, "budget/train_tokens": train_tokens,
            "time/sample_s": t_sample, "time/step_s": time.time() - t0,
        })
        for x in rollouts:
            _append(out / "rollouts.jsonl", x)
        _append(out / "metrics.jsonl", metrics)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}), flush=True)
        if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < total_steps:
            save(step + 1)

    final_metrics = evaluate(tc.save_weights_and_get_sampling_client(), renderer, tok, verifier,
                             eval_rows, args.max_tokens, args.workers)
    _append(out / "metrics.jsonl", {"step": total_steps, **final_metrics})
    print(json.dumps(final_metrics), flush=True)
    save(total_steps, final=True)


if __name__ == "__main__":
    main()
