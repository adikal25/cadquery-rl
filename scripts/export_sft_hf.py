"""Merge an MLX SFT LoRA adapter into the Hugging Face Qwen3.5-4B base model.

Produces a standalone bfloat16 Hugging Face model directory ready for PyTorch/TRL DPOTrainer,
vLLM, Unsloth, Axolotl, or mlx-lm — with no double-LoRA stacking and automatic frozen-SFT
reference policy support when training DPO with PEFT.

By default (--match-grpo), drops `linear_attn.in_proj_a` and `linear_attn.in_proj_b` LoRA
deltas so the merged weights match the exact Tinker GRPO starting checkpoint (92.5% dev pass@1).
Pass --full-mlx to merge all 248 MLX LoRA modules instead.

Usage:
    .venv/bin/python scripts/export_sft_hf.py \
        --base data/models/Qwen3.5-4B \
        --adapter runs/sft/0003480_adapters.safetensors \
        --out runs/sft_hf/qwen3.5-4b-cadquery-sft-1.5
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SKIP_FOR_GRPO_PARITY = {"linear_attn.in_proj_a", "linear_attn.in_proj_b"}
_MLX_KEY = re.compile(r"^language_model\.model\.layers\.(\d+)\.(\w+\.\w+)\.lora_([ab])$")

COPY_FILES = [
    "LICENSE",
    "chat_template.jinja",
    "config.json",
    "merges.txt",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
]

MODEL_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
datasets:
- gudo7208/CAD-Coder
tags:
- cadquery
- sft
- qwen3_5
---

# Qwen3.5-4B CadQuery SFT (epoch 1.5, merged HF weights)

Merged `bfloat16` Hugging Face checkpoint of `Qwen/Qwen3.5-4B` (revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`) fine-tuned on 4,654 CAD-Coder CadQuery examples (1.5 epochs, LoRA rank 32, scale 2.0).

{parity_note}

## Prompt & decoding contract (required for fair comparison)

Always render prompts with **`enable_thinking=False`** and the exact system prompt below:

```python
SYSTEM_PROMPT = (
    "You write CadQuery (Python) programs that build 3D CAD parts from text descriptions. "
    "Reply with exactly one ```python code block and nothing else. "
    "The program must `import cadquery as cq` and assign the final solid to a variable named `result`. "
    "Use the exact coordinates and dimensions given in the description; do not rescale or recenter the part."
)

prompt = tokenizer.apply_chat_template(
    [{{"role": "system", "content": SYSTEM_PROMPT}}, {{"role": "user", "content": user_prompt}}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
```

## Running DPO (TRL `DPOTrainer` + LoRA)

Because the SFT LoRA is already merged into these base weights, attaching a fresh `peft.LoraConfig` in TRL `DPOTrainer` automatically uses this frozen SFT checkpoint as the reference policy (no second reference model needed):

```python
import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

model_id = "<local-path-or-hf-repo-id>"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

peft_config = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.0,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,  # uses frozen merged SFT weights via disable_adapter()
    args=DPOConfig(beta=0.1, learning_rate=5e-6, max_length=2048, bf16=True, output_dir="runs/dpo"),
    train_dataset=dpo_dataset,
    processing_class=tokenizer,
    peft_config=peft_config,
)
```

## Shared DPO vs. GRPO study protocol

- **Post-SFT prompt pool:** `data/splits/post.jsonl` (1,959 prompts). Do not train on `dev.jsonl` or `test.jsonl`.
- **Verifier-call budget to match GRPO step 20:** **5,376 verifier calls** (672 prompts × 8 rollouts at `temperature=1.0`, `max_new_tokens=1536`, counting every scored completion including parse/runtime failures and tied groups).
- **Reward function (`src/cadrl/geometry.py`):** `0` for invalid; `0.10 + 0.70 * IoU + 0.20 * exp(-7.0 * d)` for valid solids.
- **Suggested DPO pair margin:** `reward(chosen) - reward(rejected) >= 0.05` (filters out surface-sampling noise on identical `IoU == 1.0` shapes).
- **Dev benchmark (439 prompts, greedy `pass@1`, `IoU >= 0.70`):**
  - SFT starting checkpoint: **92.5%** (406/439), strict (`IoU >= 0.90`): 90.4%, valid: 97.7%
  - GRPO step 20 (5,376 calls): **95.0%** (417/439), strict: 93.4%, valid: 98.9%
"""


def load_mlx_deltas(adapter_path: Path, adapter_config_path: Path, match_grpo: bool) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, float]], list[str]]:
    cfg = json.loads(adapter_config_path.read_text())
    lp = cfg["lora_parameters"]
    rank, scale = int(lp["rank"]), float(lp["scale"])
    if cfg.get("fine_tune_type") != "lora":
        raise SystemExit(f"expected plain LoRA adapter, got {cfg.get('fine_tune_type')}")

    raw: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    with safe_open(str(adapter_path), framework="pt") as f:
        for k in list(f.keys()):
            m = _MLX_KEY.match(k)
            if not m:
                raise SystemExit(f"unexpected mlx adapter key: {k}")
            layer, mod, ab = int(m[1]), m[2], m[3]
            raw.setdefault((layer, mod), {})[ab] = f.get_tensor(k)

    deltas: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    skipped: list[str] = []
    for (layer, mod), ab in sorted(raw.items()):
        a, b = ab["a"], ab["b"]
        if a.shape[1] != rank or b.shape[0] != rank:
            raise SystemExit(f"layer {layer} {mod}: rank mismatch {a.shape} {b.shape}")
        if match_grpo and mod in SKIP_FOR_GRPO_PARITY:
            skipped.append(f"layers.{layer}.{mod}")
            continue
        hf_key = f"model.language_model.layers.{layer}.{mod}.weight"
        deltas[hf_key] = (a, b, scale)
    return deltas, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, default=Path("data/models/Qwen3.5-4B"))
    ap.add_argument("--adapter", type=Path, default=Path("runs/sft/0003480_adapters.safetensors"))
    ap.add_argument("--adapter-config", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/sft_hf/qwen3.5-4b-cadquery-sft-1.5"))
    ap.add_argument(
        "--full-mlx",
        action="store_true",
        help="merge all 248 MLX LoRA modules including linear_attn.in_proj_a/b (default omits them for exact GRPO parity)",
    )
    args = ap.parse_args()

    match_grpo = not args.full_mlx
    adapter_cfg = args.adapter_config or (args.adapter.parent / "adapter_config.json")
    deltas, skipped = load_mlx_deltas(args.adapter, adapter_cfg, match_grpo=match_grpo)

    idx = json.loads((args.base / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = idx["weight_map"]
    missing = [k for k in deltas if k not in weight_map]
    if missing:
        raise SystemExit(f"{len(missing)} adapter targets missing from base model: {missing[:5]}")

    args.out.mkdir(parents=True, exist_ok=True)
    for fn in COPY_FILES:
        src = args.base / fn
        if src.exists():
            shutil.copy2(src, args.out / fn)

    shard_files = sorted(set(weight_map.values()))
    merged_count = 0
    max_abs_delta = 0.0
    for shard_name in shard_files:
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(args.base / shard_name), framework="pt") as f:
            metadata = f.metadata()
            for key in list(f.keys()):
                w = f.get_tensor(key)
                if key in deltas:
                    a, b, scale = deltas[key]
                    # MLX LoRA: y = x @ W.T + scale * (x @ A) @ B => W_hf_new = W_hf + scale * (A @ B).T
                    delta = (a.float() @ b.float()).T * scale
                    if delta.shape != w.shape:
                        raise SystemExit(f"shape mismatch on {key}: weight {w.shape} vs delta {delta.shape}")
                    max_abs_delta = max(max_abs_delta, float(delta.abs().max().item()))
                    out_tensors[key] = (w.float() + delta).to(w.dtype)
                    merged_count += 1
                else:
                    out_tensors[key] = w
        save_file(out_tensors, str(args.out / shard_name), metadata=metadata)
        print(f"wrote {shard_name} ({len(out_tensors)} tensors)", flush=True)

    if merged_count != len(deltas):
        raise SystemExit(f"expected to merge {len(deltas)} tensors, merged {merged_count}")

    parity_note = (
        "**GRPO-parity export:** Omits LoRA deltas on `linear_attn.in_proj_a` and `linear_attn.in_proj_b` "
        "(200 of 248 modules merged) so this checkpoint matches the exact Tinker GRPO starting weights "
        "(92.5% greedy `pass@1` on full 439-prompt dev)."
        if match_grpo
        else "**Full MLX export:** Merges all 248 MLX LoRA modules (including `linear_attn.in_proj_a` and `linear_attn.in_proj_b`)."
    )
    (args.out / "README.md").write_text(MODEL_CARD.format(parity_note=parity_note))
    report = {
        "base_model": "Qwen/Qwen3.5-4B",
        "base_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "source_adapter": str(args.adapter),
        "match_grpo": match_grpo,
        "merged_modules": merged_count,
        "skipped_modules_count": len(skipped),
        "max_abs_weight_delta": max_abs_delta,
    }
    (args.out / "merge_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
