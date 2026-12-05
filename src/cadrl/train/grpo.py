"""Phase 6: online GRPO from the shared SFT checkpoint (LoRA on MLX).

Each step samples k completions per prompt from the current policy, scores them with the
shared verifier, and takes `updates_per_batch` optimizer steps on a token-level clipped
surrogate (cadrl.rl.grpo_loss) with group-mean advantages. No KL term, as the plan specifies.
The run stops when the verifier budget, set equal to DPO's spend, cannot cover another group.

Choices:
- Old log-probs are recomputed after sampling, in train mode without a gradient, so they come
  from the same forward path as the update (the chunked linear-attention patch only runs in
  train mode; generation uses mlx-lm's kernel). The first pass then has ratio = 1 exactly up
  to float noise, and the sampler's own log-probs never enter the loss.
- Zero-variance groups are scored, charged and counted, but left out of the update: their
  advantages are all zero, so they would only add tokens to the normalizer.
- Truncated completions keep their verifier reward (usually 0: an unclosed fence is a
  parse_error) and train like any other completion. No extra length penalty: a truncated
  program that still parses and builds a good solid has earned its reward.
- Checkpoints are written after the update, so a crash mid-step reruns that step; its
  verifier calls are then spent twice. Each step's groups go to groups/step_NNNNNN.jsonl,
  overwritten on rerun.

Resume: rerun the same command with --resume. It restores the adapter, optimizer state,
step, verifier budget and data cursor from out_dir/state.json. To verify, run
--max-steps 2, then --resume --max-steps 4, and compare to a fresh --max-steps 4 run:
steps 3-4 must use the same row_ids (groups/), and verifier_used must continue from step 2
in metrics.jsonl. Rewards match only approximately (sampling on GPU is not bitwise
deterministic).

Usage: uv run python -m cadrl.train.grpo --config configs/grpo.yaml [--resume] [--max-steps N]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel


class GRPOConfig(BaseModel):
    model_path: str = "data/models/Qwen3.5-4B"
    sft_adapter: str = "data/models/sft/epoch-1.0"
    sft_repo: str = "adikal-25/qwen3.5-4b-cadquery-sft-mlx"
    sft_revision: str = "17a683ba6642f4b5269a55eb58baf1d4479a80f2"
    train_split: str = "data/splits/post_sft.jsonl"
    data_dir: str = "data"
    out_dir: str = "runs/grpo"
    seed: int = 0
    k: int = 8
    temp: float = 1.0
    max_tokens: int = 1536
    prompts_per_step: int = 8
    gen_batch: int = 32
    logprob_batch: int = 2
    updates_per_batch: int = 1
    clip_eps: float = 0.2
    learning_rate: float = 2e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    verifier_budget: int = 15_672
    verifier_workers: int = 8
    grad_checkpoint: bool = True
    checkpoint_every: int = 10


def rows_at(rows: list[dict], cursor: int, n: int, seed: int) -> list[dict]:
    """Rows cursor..cursor+n of an endless sequence of per-epoch shuffles; depends only on (seed, cursor)."""
    perms: dict[int, np.ndarray] = {}
    out = []
    for c in range(cursor, cursor + n):
        epoch, i = divmod(c, len(rows))
        if epoch not in perms:
            perms[epoch] = np.random.default_rng([seed, epoch]).permutation(len(rows))
        out.append(rows[perms[epoch][i]])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/grpo.yaml"))
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many total steps (smoke tests)")
    ap.add_argument("--resume", action="store_true", help="continue from out_dir/state.json")
    args = ap.parse_args()
    cfg = GRPOConfig(**(yaml.safe_load(args.config.read_text()) or {}))

    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx import nn
    from mlx.utils import tree_flatten, tree_map, tree_unflatten
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import print_trainable_parameters

    from cadrl.gated_delta_chunked import patch_qwen3_5_for_training
    from cadrl.mlx_common import load
    from cadrl.rl.grpo_loss import clipped_surrogate
    from cadrl.rl.rollout import sample_and_score, save_groups, token_logprobs
    from cadrl.rl.signal import VerifierBudget, group_advantages, is_zero_variance
    from cadrl.verifier import Verifier

    patch_qwen3_5_for_training()  # chunked linear attention; mlx-lm's training path is per-token

    out = Path(cfg.out_dir)
    state_path = out / "state.json"
    if state_path.exists() and not args.resume:
        raise SystemExit(f"{state_path} exists: pass --resume or choose a new out_dir")
    (out / "groups").mkdir(parents=True, exist_ok=True)
    (out / "grpo_config.json").write_text(cfg.model_dump_json(indent=1))
    # Same base, rank, scale and layers as the SFT adapter, so mlx_lm.load(adapter_path=out) rebuilds it.
    shutil.copy(Path(cfg.sft_adapter) / "adapter_config.json", out / "adapter_config.json")

    model, tok = load(cfg.model_path, cfg.sft_adapter)
    model.freeze()
    model.unfreeze(keys=["lora_a", "lora_b"], strict=False)  # the SFT LoRA weights keep training
    print_trainable_parameters(model)
    optimizer = optim.AdamW(learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay)

    if args.resume:
        state = json.loads(state_path.read_text())
        model.load_weights(str(out / "adapters.safetensors"), strict=False)
        optimizer.state = tree_unflatten(list(mx.load(str(out / "optimizer.safetensors")).items()))
        step, cursor, budget = state["step"], state["cursor"], VerifierBudget.from_state(state["budget"])
        train_tokens = state["train_tokens"]
        print(f"resumed at step {step}, cursor {cursor}, verifier {budget.used}/{budget.limit}", flush=True)
    else:
        step, cursor, budget, train_tokens = 0, 0, VerifierBudget(cfg.verifier_budget), 0

    rows = [json.loads(line) for line in Path(cfg.train_split).read_text().splitlines() if line]
    verifier = Verifier(Path(cfg.data_dir) / "refs")
    layer_types = {type(layer): type(layer).__call__ for layer in model.layers}

    def log(rec: dict) -> None:
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")

    if not args.resume:
        log({"kind": "header", "sft_repo": cfg.sft_repo, "sft_revision": cfg.sft_revision, "sft_adapter": cfg.sft_adapter, "config": cfg.model_dump()})

    def checkpointing(on: bool) -> None:
        """Gradient checkpointing patches the layer classes, so turn it off for generation."""
        for cls, call in layer_types.items():
            cls.__call__ = call
        if on and cfg.grad_checkpoint:
            for layer in {type(layer): layer for layer in model.layers}.values():
                grad_checkpoint(layer)

    def save(step: int) -> None:
        weights = dict(tree_flatten(model.trainable_parameters()))
        mx.save_safetensors(str(out / "adapters.safetensors"), weights)
        if step % cfg.checkpoint_every == 0:
            mx.save_safetensors(str(out / f"{step:06d}_adapters.safetensors"), weights)
        mx.save_safetensors(str(out / "optimizer.safetensors"), dict(tree_flatten(optimizer.state)))
        state = {"step": step, "cursor": cursor, "budget": budget.state(), "train_tokens": train_tokens}
        state_path.write_text(json.dumps(state))  # last, so a partial checkpoint is never resumed from

    def micro_batches(items: list[dict]):
        for s in range(0, len(items), cfg.logprob_batch):
            yield items[s : s + cfg.logprob_batch]

    def padded(xs: list[np.ndarray]):
        L = max(len(x) for x in xs)
        return mx.array(np.stack([np.pad(x, (0, L - len(x))) for x in xs]).astype(np.float32))

    while args.max_steps is None or step < args.max_steps:
        n_prompts = min(cfg.prompts_per_step, budget.remaining // cfg.k)
        if n_prompts == 0:
            print(f"verifier budget exhausted ({budget.used}/{budget.limit}); stopping", flush=True)
            break
        t0 = time.time()
        mx.random.seed(cfg.seed * 1_000_003 + step)
        batch_rows = rows_at(rows, cursor, n_prompts, cfg.seed)

        checkpointing(False)
        model.eval()
        groups = sample_and_score(model, tok, batch_rows, cfg.k, cfg.temp, cfg.max_tokens, cfg.gen_batch, verifier, budget, cfg.verifier_workers)
        cursor += n_prompts
        group_file = out / "groups" / f"step_{step + 1:06d}.jsonl"
        group_file.unlink(missing_ok=True)
        save_groups(group_file, groups)
        t_rollout = time.time() - t0

        model.train()
        items = []
        for g in groups:
            adv = group_advantages(g.rewards)
            zero_var = is_zero_variance(g.rewards)
            for c, a in zip(g.completion_ids, adv, strict=True):
                if c:
                    items.append({"p": g.prompt_ids, "c": c, "adv": a, "update": not zero_var})
        for mb in micro_batches(items):
            logp, _ = token_logprobs(model, [it["p"] for it in mb], [it["c"] for it in mb])
            mx.eval(logp)
            for b, it in enumerate(mb):
                it["old"] = np.array(logp[b, : len(it["c"])])
            mx.clear_cache()

        upd = [it for it in items if it["update"]]
        n_tokens = sum(len(it["c"]) for it in upd)
        losses, clip_fracs = [], []
        checkpointing(True)
        for _ in range(cfg.updates_per_batch if upd else 0):
            grads, loss_sum, clip_sum = None, 0.0, 0.0
            for mb in micro_batches(upd):

                def mb_loss(model, mb=mb, n_tokens=n_tokens):
                    new, mask = token_logprobs(model, [it["p"] for it in mb], [it["c"] for it in mb])
                    adv = mx.array([it["adv"] for it in mb], dtype=mx.float32)
                    return clipped_surrogate(new, padded([it["old"] for it in mb]), adv, mask, cfg.clip_eps, n_tokens, xp=mx)

                (loss, n_clip), g = nn.value_and_grad(model, mb_loss)(model)
                grads = g if grads is None else tree_map(mx.add, grads, g)
                mx.eval(grads, loss, n_clip)
                loss_sum += loss.item()
                clip_sum += n_clip.item()
                mx.clear_cache()
            grads, _ = optim.clip_grad_norm(grads, cfg.max_grad_norm)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)
            losses.append(loss_sum)
            clip_fracs.append(clip_sum / n_tokens)
        train_tokens += cfg.updates_per_batch * sum(len(it["p"]) + len(it["c"]) for it in upd)
        step += 1
        save(step)

        scores = [s for g in groups for s in g.scores]
        all_old = np.concatenate([it["old"] for it in items]) if items else np.zeros(0)
        rec = {
            "kind": "step",
            "step": step,
            "t": time.time(),
            "n_prompts": n_prompts,
            "zero_variance_share": float(np.mean([is_zero_variance(g.rewards) for g in groups])),
            "valid_rate": float(np.mean([s["valid"] for s in scores])),
            "mean_iou": float(np.mean([s["iou"] for s in scores])),
            "mean_reward": float(np.mean([s["reward"] for s in scores])),
            "entropy_proxy": float(-all_old.mean()) if all_old.size else None,
            "mean_completion_tokens": float(np.mean([len(c) for g in groups for c in g.completion_ids])),
            "truncated_rate": float(np.mean([t for g in groups for t in g.truncated])),
            "clip_frac": clip_fracs[-1] if clip_fracs else None,
            "clip_frac_per_update": clip_fracs,
            "loss": losses[0] if losses else None,
            "loss_per_update": losses,
            "update_seqs": len(upd),
            "update_tokens": n_tokens,
            "train_tokens": train_tokens,
            "verifier_used": budget.used,
            "verifier_remaining": budget.remaining,
            "rollout_s": t_rollout,
            "step_s": time.time() - t0,
        }
        log(rec)
        print(f"step {step}: reward={rec['mean_reward']:.3f} valid={rec['valid_rate']:.2f} zero_var={rec['zero_variance_share']:.2f} clip={rec['clip_frac']} verifier={budget.used}/{budget.limit} {rec['step_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
