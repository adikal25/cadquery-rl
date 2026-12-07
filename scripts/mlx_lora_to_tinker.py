"""Convert an mlx-lm LoRA adapter for Qwen3.5 into Tinker's PEFT export layout, and upload it.

Tinker's experimental external-weights import only accepts files that look exactly like what
``TrainingClient.save_weights_external`` exports for the same base model and ``LoraConfig``.
For ``Qwen/Qwen3.5-4B`` at rank 32 that export (checked 2026-12-06, tinker 0.42.0) is a PEFT
``adapter_model.safetensors`` + ``adapter_config.json`` (``lora_alpha == r``, so scaling 1.0) with
float32 tensors named ``base_model.model.model.layers.{i}.<module>.lora_{A,B}.weight``.

Mapping from mlx-lm (``language_model.model.layers.{i}.<module>.lora_{a,b}``, A [in, r], B [r, out],
delta = scale * x @ A @ B):

* names: ``language_model.model.`` -> ``base_model.model.model.``; ``lora_a/b`` -> ``lora_A/B.weight``
* A_peft = A_mlx.T ([r, in]); B_peft = scale * B_mlx.T ([out, r]); the mlx ``scale`` is folded
  into B because the export's PEFT scaling (alpha / r) is 1.
* ``linear_attn.in_proj_qkv`` (fused, out = q 2048 | k 2048 | v 4096) -> Tinker's separate
  ``in_proj_q`` / ``in_proj_k`` / ``in_proj_v``: same A, B split along the output dim. Exact.
* ``linear_attn.in_proj_a`` / ``in_proj_b`` (per-head decay and beta gates, out = 32) have **no
  Tinker counterpart**. They cannot be imported; the script refuses unless ``--drop-unsupported``
  is given, and then reports how large the dropped updates are.
* ``unembed_tokens``: mlx-lm has no LoRA there (Qwen3.5-4B ties embeddings). With
  ``--train-unembed`` the script adds it with B = 0 (a no-op) and a PEFT-style random A so it can
  still be trained on Tinker; without it the upload uses ``train_unembed=False``.

Usage:
    python scripts/mlx_lora_to_tinker.py --adapter runs/sft/0003480_adapters.safetensors \
        --out runs/tinker_import/sft-1.5 --drop-unsupported [--train-unembed] [--upload]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

BASE_MODEL = "Qwen/Qwen3.5-4B"
# Qwen3.5-4B linear-attention sizes (config: 16 key heads x 128, 32 value heads x 128).
QKV_SPLIT = {"in_proj_q": (0, 2048), "in_proj_k": (2048, 4096), "in_proj_v": (4096, 8192)}
UNSUPPORTED = {"linear_attn.in_proj_a", "linear_attn.in_proj_b"}
VOCAB, HIDDEN = 248320, 2560

# Mirrors the adapter_config.json that save_weights_external writes (r and lora_alpha filled in).
PEFT_CONFIG = {
    "alora_invocation_tokens": None, "alpha_pattern": {}, "arrow_config": None, "auto_mapping": None,
    "base_model_name_or_path": None, "bias": "none", "corda_config": None, "ensure_weight_tying": False,
    "eva_config": None, "exclude_modules": None, "fan_in_fan_out": False, "inference_mode": False,
    "init_lora_weights": True, "layer_replication": None, "layers_pattern": None, "layers_to_transform": None,
    "loftq_config": {}, "lora_alpha": None, "lora_bias": False, "lora_dropout": 0,
    "megatron_config": None, "megatron_core": "megatron.core", "modules_to_save": None, "peft_type": "LORA",
    "peft_version": "0.18.1", "qalora_group_size": 16, "r": None, "rank_pattern": {}, "revision": None,
    "target_modules": "all-linear", "target_parameters": None, "task_type": "CAUSAL_LM",
    "trainable_token_indices": None, "use_dora": False, "use_qalora": False, "use_rslora": False,
}

_KEY = re.compile(r"^language_model\.model\.layers\.(\d+)\.(\w+)\.(\w+)\.lora_([ab])$")


def convert(adapter: Path, adapter_config: Path, train_unembed: bool, drop_unsupported: bool, seed: int = 0):
    from safetensors.numpy import load_file

    cfg = json.loads(adapter_config.read_text())
    lp = cfg["lora_parameters"]
    rank, scale = int(lp["rank"]), float(lp["scale"])
    if cfg.get("fine_tune_type") != "lora":
        raise SystemExit(f"only plain LoRA adapters are supported, got {cfg.get('fine_tune_type')}")

    src = load_file(str(adapter))
    pairs: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for k, v in src.items():
        m = _KEY.match(k)
        if not m:
            raise SystemExit(f"unexpected mlx adapter key: {k}")
        layer, block, mod, ab = int(m[1]), m[2], m[3], m[4]
        pairs.setdefault((layer, f"{block}.{mod}"), {})[ab] = v.astype(np.float32)

    out: dict[str, np.ndarray] = {}
    dropped: list[dict] = []
    for (layer, mod), t in sorted(pairs.items()):
        a, b = t["a"], t["b"]  # [in, r], [r, out]
        if a.shape[1] != rank or b.shape[0] != rank:
            raise SystemExit(f"layer {layer} {mod}: rank mismatch {a.shape} {b.shape}")
        if mod in UNSUPPORTED:
            # Frobenius norm of the dropped weight update, relative to nothing (no base here).
            dropped.append({"layer": layer, "module": mod, "delta_fro": float(np.linalg.norm(scale * a @ b))})
            continue
        pre = f"base_model.model.model.layers.{layer}.{mod}"
        A, B = np.ascontiguousarray(a.T), np.ascontiguousarray(scale * b.T)  # [r, in], [out, r]
        if mod == "linear_attn.in_proj_qkv":
            if B.shape[0] != QKV_SPLIT["in_proj_v"][1]:
                raise SystemExit(f"layer {layer}: unexpected in_proj_qkv out dim {B.shape[0]}")
            for name, (lo, hi) in QKV_SPLIT.items():
                p = f"base_model.model.model.layers.{layer}.linear_attn.{name}"
                out[f"{p}.lora_A.weight"] = A.copy()
                out[f"{p}.lora_B.weight"] = np.ascontiguousarray(B[lo:hi])
        else:
            out[f"{pre}.lora_A.weight"] = A
            out[f"{pre}.lora_B.weight"] = B

    if dropped and not drop_unsupported:
        mods = sorted({d["module"] for d in dropped})
        raise SystemExit(
            f"adapter has LoRA on modules Tinker cannot import: {mods} ({len(dropped)} layer-modules). "
            "Re-run with --drop-unsupported to import without them, and measure the impact."
        )
    if train_unembed:
        # PEFT default init: kaiming_uniform(a=sqrt(5)) on A -> U(-1/sqrt(in), 1/sqrt(in)); B = 0.
        rng = np.random.default_rng(seed)
        bound = 1.0 / math.sqrt(HIDDEN)
        out["base_model.model.model.unembed_tokens.lora_A.weight"] = rng.uniform(-bound, bound, (rank, HIDDEN)).astype(np.float32)
        out["base_model.model.model.unembed_tokens.lora_B.weight"] = np.zeros((VOCAB, rank), np.float32)

    peft_cfg = dict(PEFT_CONFIG, r=rank, lora_alpha=rank)
    return out, peft_cfg, dropped, rank


def upload(out_dir: Path, rank: int, train_unembed: bool) -> str:
    import tinker
    from tinker import types

    rc = tinker.RestClient()
    lora = types.LoraConfig(rank=rank, train_mlp=True, train_attn=True, train_unembed=train_unembed)
    up = rc.external_weights_upload_start(base_model=BASE_MODEL, lora_config=lora).result()
    # As of tinker 0.42.0 the upload asks only for adapter_model.safetensors (the server derives
    # the config from lora_config); adapter_config.json is still written for PEFT users.
    missing = [n for n in up.urls if not (out_dir / n).exists()]
    if missing:
        raise SystemExit(f"Tinker expects files {sorted(up.urls)}; missing {missing}")
    for name, url in up.urls.items():
        print(f"uploading {name}", flush=True)
        url.upload(out_dir / name)
    return rc.external_weights_upload_finish(up.upload_id).result().tinker_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True, help="mlx-lm *_adapters.safetensors")
    ap.add_argument("--adapter-config", type=Path, help="mlx-lm adapter_config.json (default: next to --adapter)")
    ap.add_argument("--out", type=Path, required=True, help="directory for the PEFT files")
    ap.add_argument("--train-unembed", action="store_true", help="add a zero-effect unembed LoRA (train_unembed=True)")
    ap.add_argument("--drop-unsupported", action="store_true", help="drop linear_attn.in_proj_a/b LoRA (not importable)")
    ap.add_argument("--upload", action="store_true", help="upload to Tinker and print the tinker:// path")
    args = ap.parse_args()

    from safetensors.numpy import save_file

    tensors, peft_cfg, dropped, rank = convert(
        args.adapter, args.adapter_config or args.adapter.parent / "adapter_config.json", args.train_unembed, args.drop_unsupported
    )
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out / "adapter_model.safetensors"))
    (args.out / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2) + "\n")
    report = {
        "source": str(args.adapter), "rank": rank, "n_tensors": len(tensors), "train_unembed": args.train_unembed,
        "dropped_modules": sorted({d["module"] for d in dropped}), "n_dropped": len(dropped),
        "dropped_delta_fro_max": max((d["delta_fro"] for d in dropped), default=0.0),
    }
    print(json.dumps(report, indent=2))
    if args.upload:
        path = upload(args.out, rank, args.train_unembed)
        report["tinker_path"] = path
        print(f"TINKER_PATH {path}")
    (args.out / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
