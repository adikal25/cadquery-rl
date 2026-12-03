"""Phase 4: shared SFT checkpoint (LoRA on MLX).

Token cross-entropy on assistant answer tokens only (prompt masked), at most two epochs,
an adapter checkpoint every half epoch. Pick the checkpoint afterwards with cadrl.eval.run_eval.

Usage: uv run python -m cadrl.train.sft --config configs/sft.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from pydantic import BaseModel


class SFTConfig(BaseModel):
    model_path: str = "data/models/Qwen3.5-4B"
    train_split: str = "data/splits/sft.jsonl"
    val_split: str = "data/splits/dev.jsonl"
    out_dir: str = "runs/sft"
    seed: int = 0
    epochs: float = 2.0
    batch_size: int = 2
    grad_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_frac: float = 0.03
    lora_rank: int = 32
    lora_scale: float = 2.0  # PEFT alpha/rank
    lora_dropout: float = 0.0
    num_layers: int = -1  # all layers
    max_seq_length: int = 2048
    grad_checkpoint: bool = True
    val_batches: int = 25
    steps_per_report: int = 10
    checkpoints_per_epoch: int = 2


def _load_rows(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).open()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/sft.yaml"))
    ap.add_argument("--max-steps", type=int, default=None, help="cap optimizer steps (smoke tests)")
    args = ap.parse_args()
    cfg = SFTConfig(**(yaml.safe_load(args.config.read_text()) or {}))

    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.trainer import TrainingArgs, train
    from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters
    from mlx_lm.utils import save_config

    from cadrl.gated_delta_chunked import patch_qwen3_5_for_training
    from cadrl.mlx_common import load, sft_example

    patch_qwen3_5_for_training()  # chunked linear attention; mlx-lm's training path is per-token

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sft_config.json").write_text(cfg.model_dump_json(indent=1))

    mx.random.seed(cfg.seed)
    model, tok = load(cfg.model_path)
    train_rows, val_rows = _load_rows(cfg.train_split), _load_rows(cfg.val_split)
    train_set = [sft_example(tok, r["prompt"], r["answer"]) for r in train_rows]
    val_set = [sft_example(tok, r["prompt"], r["answer"]) for r in val_rows]
    # Drop (rather than truncate) examples whose answer would be cut off.
    n_before = len(train_set)
    train_set = [ex for ex in train_set if len(ex[0]) <= cfg.max_seq_length]
    val_set = [ex for ex in val_set if len(ex[0]) <= cfg.max_seq_length]
    print(f"train={len(train_set)} (dropped {n_before - len(train_set)} > {cfg.max_seq_length} tokens) val={len(val_set)}", flush=True)

    model.freeze()
    lora = {"rank": cfg.lora_rank, "scale": cfg.lora_scale, "dropout": cfg.lora_dropout}
    linear_to_lora_layers(model, cfg.num_layers if cfg.num_layers > 0 else len(model.layers), lora)
    print_trainable_parameters(model)
    # adapter_config.json lets mlx_lm.load(adapter_path=...) rebuild the LoRA layers.
    save_config(
        {"fine_tune_type": "lora", "num_layers": cfg.num_layers if cfg.num_layers > 0 else len(model.layers), "lora_parameters": lora, "model": cfg.model_path},
        out / "adapter_config.json",
    )

    eff_batch = cfg.batch_size * cfg.grad_accumulation_steps
    steps_per_epoch = len(train_set) // eff_batch
    total_steps = int(steps_per_epoch * cfg.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    save_every = max(1, steps_per_epoch // cfg.checkpoints_per_epoch)
    warmup = max(1, int(cfg.warmup_frac * total_steps))
    sched = optim.join_schedules(
        [optim.linear_schedule(cfg.learning_rate / 100, cfg.learning_rate, warmup), optim.cosine_decay(cfg.learning_rate, total_steps - warmup, cfg.learning_rate / 10)],
        [warmup],
    )
    print(f"effective batch={eff_batch} steps/epoch={steps_per_epoch} total={total_steps} save_every={save_every}", flush=True)

    log = (out / "metrics.jsonl").open("a")

    class Logger(TrainingCallback):
        def on_train_loss_report(self, info):
            log.write(json.dumps({"kind": "train", "t": time.time(), **info}) + "\n")
            log.flush()

        def on_val_loss_report(self, info):
            log.write(json.dumps({"kind": "val", "t": time.time(), **info}) + "\n")
            log.flush()

    # mlx-lm counts micro-batch iterations; one optimizer step = grad_accumulation_steps iterations.
    targs = TrainingArgs(
        batch_size=cfg.batch_size,
        iters=total_steps * cfg.grad_accumulation_steps,
        val_batches=cfg.val_batches,
        steps_per_report=cfg.steps_per_report,
        steps_per_eval=save_every * cfg.grad_accumulation_steps,
        steps_per_save=save_every * cfg.grad_accumulation_steps,
        adapter_file=str(out / "adapters.safetensors"),
        max_seq_length=cfg.max_seq_length,
        grad_checkpoint=cfg.grad_checkpoint,
        grad_accumulation_steps=cfg.grad_accumulation_steps,
    )
    t0 = time.time()
    train(model=model, optimizer=optim.AdamW(learning_rate=sched), train_dataset=train_set, val_dataset=val_set, args=targs, training_callback=Logger())
    print(f"done in {(time.time() - t0) / 60:.1f} min; epochs≈{total_steps / max(steps_per_epoch, 1):.2f}", flush=True)


if __name__ == "__main__":
    main()
