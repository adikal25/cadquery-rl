"""Phase 5: DPO from the shared SFT checkpoint (LoRA on MLX).

Two steps:
  pairs  sample k programs per post-SFT prompt from the SFT model, score them with the shared
         verifier under a VerifierBudget, keep one best-vs-worst pair per prompt above
         min_margin, and cache the frozen reference's summed completion log-probs.
  train  keep training the SFT LoRA weights with the sigmoid DPO loss against those cached
         log-probs.

The reference is the frozen SFT model and the pairs are fixed, so its log-probs are computed
once in ``pairs`` and ``train`` holds a single model in memory.

Resume: every save writes ``{step}_adapters.safetensors``, ``optimizer.safetensors`` and then
``state.json`` (step, tokens seen); rerunning ``train`` continues from there. The data order is a
pure function of (seed, step) and the LR schedule always spans the full run (``--max-steps`` only
stops early), so a resumed run should repeat an uninterrupted one. To verify: run
``--max-steps 4`` then ``--max-steps 8`` in one out_dir, run ``--max-steps 8`` once in a fresh
out_dir, and compare metrics.jsonl steps 5-8 (loss should agree to float noise).
``pairs`` resumes too: sampled groups are appended to groups.jsonl and skipped on rerun.

Usage:
  uv run python -m cadrl.train.dpo pairs --config configs/dpo.yaml
  uv run python -m cadrl.train.dpo train --config configs/dpo.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from functools import cache
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel

from cadrl.rl.preference import (
    PairRecord,
    dpo_loss,
    load_pairs,
    save_pairs,
    select_pair,
)
from cadrl.rl.signal import VerifierBudget


class DPOConfig(BaseModel):
    model_path: str = "data/models/Qwen3.5-4B"
    sft_adapter: str = "data/models/sft/epoch-1.0"
    sft_hf_repo: str = "adikal-25/qwen3.5-4b-cadquery-sft-mlx"
    sft_hf_revision: str = "17a683ba6642f4b5269a55eb58baf1d4479a80f2"
    data_dir: str = "data"
    pairs_split: str = "data/splits/post_sft.jsonl"
    out_dir: str = "runs/dpo"
    seed: int = 0
    # pairs
    k: int = 8
    temp: float = 1.0
    max_tokens: int = 1536
    gen_batch: int = 32
    prompts_per_chunk: int = 32
    workers: int = 10
    min_margin: float = 0.1
    verifier_budget: int = 15_672
    max_seq_length: int = 2048
    # train
    beta: float = 0.1
    learning_rate: float = 5e-6
    weight_decay: float = 0.0
    warmup_frac: float = 0.1
    epochs: float = 2.0
    grad_accumulation_steps: int = 16  # one pair per micro-batch
    max_train_tokens: int | None = None
    grad_checkpoint: bool = True
    steps_per_save: int = 20


def _load_rows(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).open()]


def _reference(cfg: DPOConfig) -> dict:
    return {"model_path": cfg.model_path, "sft_adapter": cfg.sft_adapter, "hf_repo": cfg.sft_hf_repo, "hf_revision": cfg.sft_hf_revision}


def _stats(x: list[float]) -> dict:
    if not x:
        return {}
    a = np.asarray(x)
    return {"mean": float(a.mean()), "min": float(a.min()), "p10": float(np.percentile(a, 10)), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "max": float(a.max())}


def pairs(cfg: DPOConfig, limit: int | None) -> None:
    import mlx.core as mx

    from cadrl.gated_delta_chunked import patch_qwen3_5_for_training
    from cadrl.mlx_common import load
    from cadrl.rl.rollout import (
        load_groups,
        sample_and_score,
        save_groups,
        token_logprobs,
    )
    from cadrl.verifier import Verifier

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dpo_config.json").write_text(cfg.model_dump_json(indent=1))
    mx.random.seed(cfg.seed)
    model, tok = load(cfg.model_path, cfg.sft_adapter)

    # Shuffle so a budget cut takes a random subset, then cap prompts at what the budget covers.
    rows = _load_rows(cfg.pairs_split)
    random.Random(cfg.seed).shuffle(rows)
    rows = rows[: cfg.verifier_budget // cfg.k][:limit]
    groups_path = out / "groups.jsonl"
    groups = load_groups(groups_path) if groups_path.exists() else []
    done = {g.row_id for g in groups}
    budget = VerifierBudget(cfg.verifier_budget)
    budget.charge(cfg.k * len(groups))
    verifier = Verifier(Path(cfg.data_dir) / "refs")
    todo = [r for r in rows if r["row_id"] not in done]
    t0 = time.time()
    for start in range(0, len(todo), cfg.prompts_per_chunk):
        new = sample_and_score(model, tok, todo[start : start + cfg.prompts_per_chunk], cfg.k, cfg.temp, cfg.max_tokens, cfg.gen_batch, verifier, budget, cfg.workers)
        save_groups(groups_path, new)
        groups += new
        print(f"sampled {len(groups)}/{len(rows)} prompts, verifier calls {budget.used}/{budget.limit}", flush=True)
    t_sample = time.time() - t0

    stop_id = tok.convert_tokens_to_ids("<|im_end|>")
    recs: list[PairRecord] = []
    n_too_long = 0
    for g in groups:
        p = select_pair(g, cfg.min_margin, stop_id)
        if p is None:
            continue
        if len(p.prompt_ids) + max(len(p.chosen_ids), len(p.rejected_ids)) > cfg.max_seq_length:
            n_too_long += 1
            continue
        recs.append(p)

    # Same forward path as train's policy: patched chunked attention in training mode (no
    # dropout in LoRA), so policy == reference exactly at step 0 rather than up to kernel noise.
    patch_qwen3_5_for_training()
    model.train()
    t1 = time.time()
    for i, p in enumerate(recs):
        logp, mask = token_logprobs(model, [p.prompt_ids, p.prompt_ids], [p.chosen_ids, p.rejected_ids])
        s = (logp * mask).sum(axis=1)
        mx.eval(s)
        p.ref_chosen_logp, p.ref_rejected_logp = s.tolist()
        mx.clear_cache()
        if (i + 1) % 100 == 0:
            print(f"reference log-probs {i + 1}/{len(recs)}", flush=True)
    save_pairs(out / "pairs.jsonl", recs)

    kinds = [p.kind for p in recs]
    summary = {
        "reference": _reference(cfg),
        "groups_sampled": len(groups),
        "groups_all_invalid": sum(not any(s["valid"] for s in g.scores) for g in groups),
        "pairs_kept": len(recs),
        "pairs_dropped_too_long": n_too_long,
        "pairs_by_kind": {k: kinds.count(k) for k in ("valid_vs_valid", "valid_vs_invalid")},
        "margin": _stats([p.margin for p in recs]),
        "margin_by_kind": {k: _stats([p.margin for p in recs if p.kind == k]) for k in ("valid_vs_valid", "valid_vs_invalid")},
        "min_margin": cfg.min_margin,
        "truncated_rate": float(np.mean([t for g in groups for t in g.truncated])) if groups else None,
        "pair_tokens": sum(p.n_tokens for p in recs),
        "verifier": budget.state(),
        "sample_minutes": t_sample / 60,
        "reference_minutes": (time.time() - t1) / 60,
    }
    (out / "pairs_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def train(cfg: DPOConfig, max_steps: int | None) -> None:
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_flatten, tree_map, tree_unflatten
    from mlx_lm.tuner.trainer import grad_checkpoint

    from cadrl.gated_delta_chunked import patch_qwen3_5_for_training
    from cadrl.mlx_common import load
    from cadrl.rl.rollout import token_logprobs

    out = Path(cfg.out_dir)
    summary = json.loads((out / "pairs_summary.json").read_text())
    if summary["reference"] != _reference(cfg):
        raise SystemExit(f"pairs were cached against {summary['reference']}, config says {_reference(cfg)}; rerun `pairs`")
    data = load_pairs(out / "pairs.jsonl")
    if any(p.ref_chosen_logp is None or p.ref_rejected_logp is None for p in data):
        raise SystemExit("pairs.jsonl has pairs without reference log-probs; rerun `pairs`")
    (out / "dpo_config.json").write_text(cfg.model_dump_json(indent=1))

    patch_qwen3_5_for_training()  # chunked linear attention; mlx-lm's training path is per-token
    mx.random.seed(cfg.seed)
    model, _ = load(cfg.model_path, cfg.sft_adapter)
    # The SFT LoRA weights are the policy; the base stays frozen.
    model.freeze()
    model.unfreeze(keys=["lora_a", "lora_b"], strict=False)
    model.train()
    if cfg.grad_checkpoint:
        grad_checkpoint(model.layers[0])
    # Same base, rank, scale and layers as SFT, so mlx_lm.load(adapter_path=out) rebuilds it.
    shutil.copy(Path(cfg.sft_adapter) / "adapter_config.json", out / "adapter_config.json")

    accum = cfg.grad_accumulation_steps
    steps_per_epoch = len(data) // accum
    total_steps = int(steps_per_epoch * cfg.epochs)
    if total_steps < 1:
        raise SystemExit(f"{len(data)} pairs is less than one optimizer step of {accum}")
    warmup = max(1, int(cfg.warmup_frac * total_steps))
    sched = optim.join_schedules(
        [optim.linear_schedule(cfg.learning_rate / 100, cfg.learning_rate, warmup), optim.cosine_decay(cfg.learning_rate, total_steps - warmup, cfg.learning_rate / 10)],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=cfg.weight_decay)

    step, tokens = 0, 0
    saved = 0
    state_path = out / "state.json"
    if state_path.exists():
        st = json.loads(state_path.read_text())
        step, tokens = st["step"], st["tokens_seen"]
        saved = step
        model.load_weights(str(out / st["adapter_file"]), strict=False)
        opt.state = tree_unflatten(list(mx.load(str(out / "optimizer.safetensors")).items()))
        print(f"resumed at step {step} from {st['adapter_file']}", flush=True)

    per_epoch = steps_per_epoch * accum  # drop the remainder so every step has a full batch

    @cache
    def order(epoch: int) -> np.ndarray:
        return np.random.default_rng(cfg.seed + epoch).permutation(len(data))

    def pair_at(i: int) -> PairRecord:
        epoch, pos = divmod(i, per_epoch)
        return data[order(epoch)[pos]]

    def loss_fn(model, prompt_ids, chosen_ids, rejected_ids, ref):
        logp, mask = token_logprobs(model, [prompt_ids, prompt_ids], [chosen_ids, rejected_ids])
        s = (logp * mask).sum(axis=1)
        loss, _ = dpo_loss(mx, s[:1], s[1:], ref[:1], ref[1:], cfg.beta)
        return loss, s

    def save(step: int) -> None:
        name = f"{step:07d}_adapters.safetensors"
        adapters = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(out / name), adapters)
        mx.save_safetensors(str(out / "adapters.safetensors"), adapters)
        mx.save_safetensors(str(out / "optimizer.tmp.safetensors"), dict(tree_flatten(opt.state)))
        os.replace(out / "optimizer.tmp.safetensors", out / "optimizer.safetensors")
        tmp = out / "state.tmp.json"
        tmp.write_text(json.dumps({"step": step, "tokens_seen": tokens, "adapter_file": name}))
        os.replace(tmp, state_path)

    lvg = nn.value_and_grad(model, loss_fn)
    end = total_steps if max_steps is None else min(total_steps, max_steps)
    print(f"pairs={len(data)} effective batch={accum} steps/epoch={steps_per_epoch} total={total_steps} run to={end}", flush=True)
    log = (out / "metrics.jsonl").open("a")
    t0 = time.time()
    while step < end and (cfg.max_train_tokens is None or tokens < cfg.max_train_tokens):
        acc = None
        pi, ref = [], []
        for j in range(accum):
            p = pair_at(step * accum + j)
            r = [p.ref_chosen_logp, p.ref_rejected_logp]
            (_, s), g = lvg(model, p.prompt_ids, p.chosen_ids, p.rejected_ids, mx.array(r))
            acc = g if acc is None else tree_map(mx.add, acc, g)
            mx.eval(acc, s)
            pi.append(s.tolist())
            ref.append(r)
            tokens += p.n_tokens
        opt.update(model, tree_map(lambda x: x / accum, acc))
        mx.eval(model.parameters(), opt.state)
        step += 1

        pi_a, ref_a = np.asarray(pi), np.asarray(ref)
        loss, z = dpo_loss(np, pi_a[:, 0], pi_a[:, 1], ref_a[:, 0], ref_a[:, 1], cfg.beta)
        rec = {
            "step": step,
            "t": time.time(),
            "loss": float(loss),
            "reward_accuracy": float((z > 0).mean()),
            "implicit_margin": float(z.mean()),
            "chosen_logp_drift": float((pi_a[:, 0] - ref_a[:, 0]).mean()),
            "rejected_logp_drift": float((pi_a[:, 1] - ref_a[:, 1]).mean()),
            "lr": float(sched(step - 1)),
            "tokens_seen": tokens,
            "epoch": step * accum / per_epoch,
            "elapsed_min": (time.time() - t0) / 60,
            "peak_mem_gb": mx.get_peak_memory() / 1e9,
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items() if k != "t"), flush=True)
        if step % cfg.steps_per_save == 0:
            save(step)
            saved = step
        mx.clear_cache()
    if saved != step:
        save(step)
    print(f"done at step {step}, tokens {tokens}, {(time.time() - t0) / 60:.1f} min this run", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "train"])
    ap.add_argument("--config", type=Path, default=Path("configs/dpo.yaml"))
    ap.add_argument("--max-steps", type=int, default=None, help="train: stop after this optimizer step (schedule still spans the full run)")
    ap.add_argument("--limit", type=int, default=None, help="pairs: cap prompts (smoke tests)")
    args = ap.parse_args()
    cfg = DPOConfig(**(yaml.safe_load(args.config.read_text()) or {}))
    if args.cmd == "pairs":
        pairs(cfg, args.limit)
    else:
        train(cfg, args.max_steps)


if __name__ == "__main__":
    main()
