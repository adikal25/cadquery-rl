# DPO Collaborator & Agent Handoff Guide

This document is written so either a human collaborator or an AI coding agent (e.g., Claude Code) can run the **DPO branch** of this study on **Tinker**, **PyTorch GPUs** (TRL / Unsloth / Axolotl / vLLM), or **Apple Silicon (MLX)** while staying strictly apples-to-apples with the completed **SFT** and **GRPO** baselines.

## 0. Start Here

| What | Where |
| --- | --- |
| Code | https://github.com/adikal25/cadquery-rl (`main`) |
| Data (splits + reference solids) | https://huggingface.co/datasets/adikal-25/cadquery-rl-data (public; `test.jsonl` withheld) |
| SFT starting adapter (MLX) | https://huggingface.co/adikal-25/qwen3.5-4b-cadquery-sft-mlx (`epoch-1.5/`) |

```bash
git clone https://github.com/adikal25/cadquery-rl.git && cd cadquery-rl
uv sync                                   # Python 3.11 env in .venv
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('adikal-25/cadquery-rl-data', repo_type='dataset', local_dir='data')"
.venv/bin/pytest -q                       # verifier sanity check before spending compute
```

Then pick a backend in Section 3 and follow Sections 2, 5 and 6 exactly. Return the artifacts listed in Section 6.

---

## 1. Study Goal & Current State

We compare **SFT + DPO** vs. **SFT + GRPO** on text-to-CadQuery Python generation starting from the same **Qwen3.5-4B** SFT checkpoint, scored by the same sandboxed CadQuery B-Rep/manifold verifier (`src/cadrl/verifier.py`), under the same verifier-call budget.

### Already completed (dev split, 439 prompts, greedy `pass@1`)

| Model | Dev `pass@1` (`IoU ≥ 0.70`) | Strict (`IoU ≥ 0.90`) | Valid-solid rate | Mean IoU | Verifier calls used |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT (`epoch-1.5`, GRPO-parity weights) | **92.5%** (406/439) | 90.4% | 97.7% | 0.9322 | 0 |
| SFT + GRPO (`step 20`, comparison target) | **95.0%** (417/439) | 93.4% | 98.9% | 0.9570 | **5,120** (640 prompts × 8)* |
| SFT + GRPO (`step 30`) | **95.0%** (417/439) | 93.6% | 98.6% | 0.9586 | 7,680 (960 prompts × 8) |

> \*Note on GRPO step-20 budget: `runs/grpo_tinker/run1/checkpoints.jsonl` records `step=20` (saved after 0-indexed step `19`, i.e., 20 optimizer steps × 32 prompts × 8 rollouts) at **`5,120` verifier calls** and `2,748,523` training tokens. (The 0-indexed `"step": 20` row in `metrics.jsonl` is the 21st step = `5,376` calls, which `.agents/tasks/todo.md` references.) Match DPO's rollout budget to **`5,120` verifier calls** (640 prompts × 8) — or `5,376` (672 × 8) if matching the `todo.md` note — and log the exact count.

Full per-prompt dev results for SFT and GRPO live in `runs/eval/grpo_dev_full/{sft,step20,step30}.jsonl` so you can compute **paired bootstrap 95% CIs** between DPO, SFT, and GRPO directly.

---

## 2. Non-Negotiable Comparability Rules

Any agent implementing DPO **must** preserve all six of these invariants:

1. **Base model & revision:** `Qwen/Qwen3.5-4B` at commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.
2. **Shared starting checkpoint:** SFT `epoch-1.5` (`0003480_adapters.safetensors`, LoRA rank 32, scale 2.0), **with `linear_attn.in_proj_a` and `linear_attn.in_proj_b` LoRA deltas omitted** so the initial weights match Tinker GRPO exactly (see Section 3).
3. **Exact chat template & system prompt (`src/cadrl/data/dataset.py`, `src/cadrl/mlx_common.py`):**
   - Always disable thinking: `enable_thinking=False` (on Tinker, use renderer `qwen3_5_disable_thinking`). This appends an empty `<think>\n\n</think>\n\n` prefix before the assistant response.
   - Always use this verbatim `SYSTEM_PROMPT`:
     ```text
     You write CadQuery (Python) programs that build 3D CAD parts from text descriptions. Reply with exactly one ```python code block and nothing else. The program must `import cadquery as cq` and assign the final solid to a variable named `result`. Use the exact coordinates and dimensions given in the description; do not rescale or recenter the part.
     ```
4. **Split discipline:**
   - Sample DPO rollouts and train **only** on `data/splits/post.jsonl` (1,959 prompts).
   - Tune hyperparameters and select checkpoints **only** on `data/splits/dev.jsonl` (439 prompts).
   - **Never** train on, tune on, or inspect `data/splits/test.jsonl` (882 prompts). Final locked-test evaluation runs once after the protocol is frozen.
5. **Shared verifier & reward (`src/cadrl/verifier.py`, `src/cadrl/geometry.py`):**
   - Keep the verifier **local** (CadQuery + `manifold3d` sandbox). Never relax validity checks, never rescale/recenter solids.
   - Reward: `0.0` if invalid; `0.10 + 0.70 * IoU + 0.20 * exp(-7.0 * d)` if valid (`β = 7.0`, where `d` is unsquared symmetric mean Euclidean Chamfer distance divided by `diag_gt` on fixed-seed 4,096 surface points).
   - **Count every single verifier call** toward the shared budget, including parse failures, runtime errors, timeouts, and zero-variance / no-pair groups.
6. **Secrets & git hygiene:**
   - Never commit `.env`, `TINKER_API_KEY`, `HF_TOKEN`, or private `tinker://` checkpoint paths.

---

## 3. Getting the Shared SFT Starting Checkpoint

Pick the path that matches your compute backend.

### Path A — Running DPO on Tinker (recommended if you have a Tinker key)

Read `.claude/skills/tinker/SKILL.md` first — it documents the exact `tinker==0.42.0` / `tinker-cookbook==0.8.0` APIs verified for this repo.

1. **Download the public MLX SFT `epoch-1.5` adapter from Hugging Face** (if you don't already have `runs/sft/0003480_adapters.safetensors` locally):
   ```python
   from huggingface_hub import snapshot_download
   local = snapshot_download(
       "adikal-25/qwen3.5-4b-cadquery-sft-mlx",
       allow_patterns="epoch-1.5/*",
       local_dir="runs/sft_public",
   )
   ```
   That gives `runs/sft_public/epoch-1.5/adapters.safetensors` and `runs/sft_public/epoch-1.5/adapter_config.json`.

2. **Convert & upload to your Tinker org** using the repo's script (`scripts/mlx_lora_to_tinker.py`):
   ```bash
   set -a && . ./.env && set +a   # provides TINKER_API_KEY
   .venv/bin/python scripts/mlx_lora_to_tinker.py \
     --adapter runs/sft_public/epoch-1.5/adapters.safetensors \
     --adapter-config runs/sft_public/epoch-1.5/adapter_config.json \
     --out runs/tinker_import/sft-1.5 \
     --drop-unsupported \
     --upload
   ```
   - `--drop-unsupported` drops `linear_attn.in_proj_a` and `linear_attn.in_proj_b` (48 layer-modules that Tinker does not expose), splits fused `linear_attn.in_proj_qkv` into `in_proj_q/k/v`, and uploads the exact 496-tensor PEFT archive Tinker expects (`rank=32`, `train_mlp=True`, `train_attn=True`, `train_unembed=False`).
   - Save the printed `tinker://.../external_weights/upload` path in your local `.env` as `TINKER_SFT_INIT=...`.
   - **Sanity check:** run `scripts/eval_tinker_dev.py` on `$TINKER_SFT_INIT` (or a small slice of `dev.jsonl`); on full dev it should reproduce **92.5% `pass@1`** (406/439).

3. **How to implement DPO on Tinker:**
   - **Step 1 — Offline rollout sampling & scoring:**
     Load a frozen sampling client from `$TINKER_SFT_INIT` (via `tc = sc.create_training_client_from_state(sft_init); ref_sampler = tc.save_weights_and_get_sampling_client(name="sft-ref")`).
     Sample `k = 8` completions per prompt for `N = 640` shuffled prompts from `data/splits/post.jsonl` (`640 × 8 = 5,120` verifier calls; `temperature=1.0`, `top_p=1.0`, `top_k=-1`, `max_tokens=1536`, `stop=renderer.get_stop_sequences()`).
     Score every completion locally with `cadrl.verifier.Verifier(Path("data/refs"))` and cache all rollouts + constructed preference pairs to disk (`runs/dpo_tinker/<run>/rollouts.jsonl` and `pairs.jsonl`).
   - **Step 2 — Precompute reference logprobs:**
     Use the **frozen** SFT sampling client `ref_sampler.compute_logprobs(model_input)` on every `(prompt + chosen)` and `(prompt + rejected)` sequence. Cache them so DPO epochs are fast and reproducible.
   - **Step 3 — DPO training loop on Tinker:**
     Tinker has **no built-in `loss_fn="dpo"`**. Use `tc.forward_backward_custom(data, loss_fn)` following `tinker_cookbook/preference/train_dpo.py` (`compute_dpo_loss`):
     - Start `tc = sc.create_training_client_from_state(sft_init)` (weights only, fresh optimizer).
     - Note: in `forward_backward_custom`, only `target_tokens` and `weights` (0 on prompt tokens, 1 on completion tokens) reach the server; `loss_fn(data, logprobs_list)` runs client-side in PyTorch and returns `(loss_tensor, metrics)`.
     - Standard pairwise DPO loss over batch of `(chosen, rejected)` pairs:
       $$\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left(\beta_{\text{DPO}}\big[(\log \pi_\theta(y_w|x) - \log \pi_{\text{ref}}(y_w|x)) - (\log \pi_\theta(y_l|x) - \log \pi_{\text{ref}}(y_l|x))\big]\right)$$
       where $\log \pi(y|x)$ is the sum of completion-token logprobs (masked by `weights`).
     - **Tinker gotcha:** If a client-side `loss_fn` raises an exception, it poisons the `TrainingClient` — recreate `tc` from the last saved state if that happens.
     - Save periodic sampler weights (`tc.save_weights_for_sampler(...)`) and evaluate on `dev.jsonl` using `scripts/eval_tinker_dev.py`.

---

### Path B — Running DPO on PyTorch GPUs (TRL `DPOTrainer`, vLLM, Unsloth, Axolotl, LLaMA-Factory)

> **Important warning:** Do **not** load `runs/tinker_import/sft-1.5/adapter_model.safetensors` with Hugging Face `peft`! That archive uses Tinker's split `in_proj_q/k/v` keys and `base_model.model.model.layers.*` prefix, which do **not** match Hugging Face's `Qwen3_5ForConditionalGeneration` / `Qwen3_5ForCausalLM` module names.

Instead, use the **merged `bfloat16` Hugging Face checkpoint** (exact GRPO-parity weights):

1. **Get or build the merged HF model:**
   - If the merged repo has been uploaded to Hugging Face (ask your collaborator for the repo ID, e.g., `adikal-25/qwen3.5-4b-cadquery-sft-1.5`), load it directly by repo ID.
   - Or build it locally in ~17 seconds from `Qwen/Qwen3.5-4B` (`851bf6e8`) + `adikal-25/qwen3.5-4b-cadquery-sft-mlx` (`epoch-1.5`):
     ```bash
     .venv/bin/python scripts/export_sft_hf.py \
       --base data/models/Qwen3.5-4B \
       --adapter runs/sft/0003480_adapters.safetensors \
       --out runs/sft_hf/qwen3.5-4b-cadquery-sft-1.5
     ```
     By default this omits `linear_attn.in_proj_a` and `linear_attn.in_proj_b` (200/248 modules merged) for exact parity with Tinker GRPO. It has been verified to load cleanly under both `AutoModelForCausalLM` (`Qwen3_5ForCausalLM`) and `AutoModelForImageTextToText` (`Qwen3_5ForConditionalGeneration`) in `transformers>=5.x` and to match Tinker SFT's greedy CadQuery IoUs to 4 decimal places.

2. **Step 1 — Sample rollouts (vLLM / SGLang / Transformers):**
   - Load the merged HF checkpoint, render prompts with `enable_thinking=False` and `SYSTEM_PROMPT`, sample `k = 8` completions at `temperature=1.0`, `top_p=1.0`, `max_tokens=1536` for `640` prompts from `data/splits/post.jsonl` (`5,120` verifier calls).
   - Score all 5,120 completions with `cadrl.verifier.Verifier(Path("data/refs"))` (Linux or macOS; CPU-only, runs fast with `--workers 10`+).

3. **Step 2 — Train DPO with TRL `DPOTrainer`:**
   Because the SFT LoRA is already merged into the base weights, attaching a fresh LoRA with `ref_model=None` makes `DPOTrainer` use the **frozen merged SFT model as the exact reference policy** via `disable_adapter()` — zero extra VRAM and no double-LoRA stacking:
   ```python
   import torch
   from peft import LoraConfig
   from transformers import AutoModelForCausalLM, AutoTokenizer
   from trl import DPOConfig, DPOTrainer

   MODEL_ID = "runs/sft_hf/qwen3.5-4b-cadquery-sft-1.5"  # or HF repo ID
   tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
   model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")

   peft_config = LoraConfig(
       r=32,
       lora_alpha=64,
       lora_dropout=0.0,
       target_modules="all-linear",
       task_type="CAUSAL_LM",
   )

   trainer = DPOTrainer(
       model=model,
       ref_model=None,  # frozen merged SFT weights act as reference policy
       args=DPOConfig(
           beta=0.1,
           learning_rate=5e-6,
           lr_scheduler_type="cosine",
           warmup_ratio=0.05,
           per_device_train_batch_size=2,
           gradient_accumulation_steps=8,
           num_train_epochs=2,
           max_length=2048,
           max_prompt_length=1280,
           bf16=True,
           logging_steps=5,
           save_strategy="epoch",
           output_dir="runs/dpo_trl/run1",
       ),
       train_dataset=dpo_dataset,  # columns: prompt, chosen, rejected (pre-formatted or chat messages with enable_thinking=False!)
       processing_class=tokenizer,
       peft_config=peft_config,
   )
   trainer.train()
   ```
   > **Check TRL chat formatting:** If passing conversational `[{"role": ...}]` columns to TRL, verify TRL applies `enable_thinking=False` to `tokenizer.apply_chat_template`. The safest approach is to pass **pre-rendered strings** (`prompt` rendered with `enable_thinking=False`, `chosen` and `rejected` ending in `<|im_end|>`) so there is zero risk of thinking tokens leaking in.

---

### Path C — Running DPO Locally on Apple Silicon (MLX)

- You can load either the public MLX adapter (`adikal-25/qwen3.5-4b-cadquery-sft-mlx`, subfolder `epoch-1.5`) or the merged HF folder directly with `mlx_lm.load(...)`.
- **Critical Qwen3.5 training patch:** Stock `mlx-lm` falls back to a slow OOM-prone per-token loop for Qwen3.5 linear attention during training. Import and apply `src/cadrl/gated_delta_chunked.py` (see `src/cadrl/train/sft.py` for how it patches the model).
- **Eval / rollout OOM safeguard:** Use `--batch 4 --chunk-size 64` in `src/cadrl/eval/run_eval.py` so macOS reclaims Metal memory between chunks.

---

## 4. Environment & Data Setup on a Fresh Machine

`data/` is gitignored because reference meshes and model weights are large.

### Install dependencies
```bash
uv sync
```
- Python 3.11 is pinned (`.python-version`) because `cadquery==2.3.1` + `ocp` require Python 3.11 and `numpy<2`.
- `pyproject.toml` overrides `nlopt` with an import-only stub (`stubs/nlopt`) so `cadquery` installs cleanly on Apple Silicon arm64 with `numpy<2`. (On Linux x86_64 GPUs, `uv sync` also works with the stub, or you can run the verifier on a Mac/CPU box while GPU/Tinker handles generation and training.)
- `cadrl.sandbox` automatically sets OCCT single-thread environment variables via `src/cadrl/_preload.py` and runs every candidate program in an isolated `forkserver` child with memory/CPU/timeout limits.
- Verify your verifier works before spending any compute:
  ```bash
  .venv/bin/pytest -q
  ```

### Reproduce identical `data/refs/` and `data/splits/`

**Primary option — download from the public Hugging Face dataset** [`adikal-25/cadquery-rl-data`](https://huggingface.co/datasets/adikal-25/cadquery-rl-data) (no login needed):

```python
from huggingface_hub import snapshot_download
snapshot_download("adikal-25/cadquery-rl-data", repo_type="dataset", local_dir="data")
```

This populates `data/refs/` and `data/splits/` (`sft.jsonl`, `post.jsonl`, `dev.jsonl`, `test_manifest.json`). **`test.jsonl` is intentionally withheld** — the owner runs the locked test eval, so you never need it. Collaborators should verify only the `sft`/`post`/`dev` row counts below; the test-manifest parity script further down applies only to the owner or to the rebuild path.

**Fallback — rebuild deterministically** from Hugging Face `gudo7208/CAD-Coder` (`cad_data_train_high.json` at revision `cd71610`), which also regenerates `test.jsonl`:

```bash
.venv/bin/python -m cadrl.data.build_refs --workers 10
.venv/bin/python -m cadrl.data.split
```

Confirm split parity (collaborators: check `sft`/`post`/`dev` counts; the `test.jsonl` line and manifest hash apply to the owner / rebuild path only):
- `sft.jsonl`: 4,703 rows
- `post.jsonl`: **1,959 rows** (DPO training pool)
- `dev.jsonl`: **439 rows** (dev eval)
- `test.jsonl`: **882 rows**, manifest `sha256` must equal `b2516d509063160cf87a75dd55566a2fc1f302d623e9bc196472ed46c92064f2`.

**How the manifest `sha256` is computed (do not use `shasum` on the file):** it is *not* a hash of the raw `test.jsonl` bytes. `cadrl.data.split` hashes `"\n".join(f"{row_id}\t{code_sha}")` over the test rows in file order (UTF-8), where `code_sha` is the per-row reference-code hash stored in each jsonl row. `shasum -a 256 data/splits/test.jsonl` will therefore never match. Owner / rebuild path only (requires `test.jsonl`), check parity with:

```bash
.venv/bin/python - <<'PY'
import json, hashlib
rows = [json.loads(l) for l in open("data/splits/test.jsonl")]
m = json.load(open("data/splits/test_manifest.json"))
h = hashlib.sha256("\n".join(f"{r['row_id']}\t{r['code_sha']}" for r in rows).encode()).hexdigest()
assert h == m["sha256"] and [r["row_id"] for r in rows] == m["row_ids"], "split mismatch"
print("test split parity OK", len(rows), h)
PY
```

Also confirm `sft`/`post`/`dev` (and `test`, if you have it) row_ids are pairwise disjoint (they are in the reference data).

---

## 5. Building High-Quality DPO Pairs (Empirical Gotchas!)

Before writing pair-construction logic, heed these findings from our post-SFT pilot (`runs/eval/post-sft-pilot/samples.jsonl`) and GRPO run (`runs/grpo_tinker/run1/metrics.jsonl`):

1. **Watch out for Monte Carlo surface-sampling noise on `IoU == 1.0` solids!**
   - `src/cadrl/geometry.py` computes Chamfer distance `d` using `trimesh.sample.sample_surface(..., n=4096, seed=0)`.
   - Two programs that build the **exact same solid** via different CadQuery APIs (e.g., `.box(...)` vs. `.moveTo()...lineTo().extrude(...)`) get different OCCT triangle orderings → different 4,096-point surface samples → `IoU = 1.0` with `d ≈ 0.003–0.004`, creating a **fake reward gap of `0.005–0.011`**.
   - **Rule:** Require a minimum reward margin of **`Δr = reward(chosen) - reward(rejected) >= 0.05`** (and consider sweeping `0.05` vs `0.10` on dev using the already-cached rollouts—zero extra verifier calls!). Never form pairs with `Δr < 0.05`.

2. **Expected pair yield from `post.jsonl`:**
   - At `T = 1.0`, `k = 8`, the SFT checkpoint already gets ~80–85% rollout pass rate and ~22–35% zero-variance groups (all 8 attempts identical `1.0` reward).
   - Out of **640 sampled prompts** (`5,120` verifier calls), expect roughly **250–380 prompts** to yield at least one clean preference pair with `Δr ≥ 0.05`.
   - **Pair selection:** Start with **1 best-vs-worst pair per qualifying prompt** (`argmax(r)` vs `argmin(r)` where `r_max - r_min >= 0.05`) so harder prompts don't overwhelm the batch; optionally compare against up to 2–3 disjoint pairs per prompt (e.g., including both a `valid-vs-valid` geometric pair and a `valid-vs-invalid` syntax/API pair when available) — reusing the exact same cached rollouts costs **0 extra verifier calls**.
   - **Track pair composition in logs:** record counts of `valid-vs-valid` pairs vs `valid-vs-invalid` pairs, mean/median `Δr`, and share of prompts with no usable pair.

3. **Recommended DPO hyperparameters to sweep (on dev, reusing cached rollouts):**
   - `dpo_beta`: start at `0.1` (try `0.05` and `0.2` if needed).
   - Learning rate (LoRA `r=32`): `5e-6` to `2e-5` (GRPO used `2e-5` on Tinker; DPO often prefers `5e-6`–`1e-5` to avoid regressing on the 92.5% of prompts SFT already solves).
   - Epochs over cached pairs: `1` to `3` (watch dev `pass@1` and `valid_solid_rate` every epoch / half-epoch — SFT entropy is already low at ~0.04–0.05 NLL, so over-training DPO can cause mode collapse or length drift).
   - **Optional variant worth testing (after the vanilla uniform-`post` run):** Since uniform sampling spends ~30% of verifier calls on already-solved easy prompts, you can compare uniform sampling vs. sampling harder `post.jsonl` strata (`stratum` with `ext2`/`ext3`), as long as you report both clearly and keep the `5,120` verifier-call cap.

---

## 6. Evaluation & Required Deliverables

Evaluate every DPO checkpoint on **all 439 prompts of `data/splits/dev.jsonl`** with **greedy decoding (`temperature=0.0`, `max_tokens=1536`, `enable_thinking=False`, 1 attempt, no retries)**.

- **On Tinker:**
  ```bash
  set -a && . ./.env && set +a
  PYTHONPATH=src .venv/bin/python scripts/eval_tinker_dev.py \
    --out runs/eval/dpo_dev_full \
    sft=$TINKER_SFT_INIT dpo_ep1=tinker://.../sampler_weights/ep1 ...
  ```
- **On local MLX / merged HF model:**
  ```bash
  .venv/bin/python -u -m cadrl.eval.run_eval \
    --name dpo-ep1 --split dev \
    --model <path-to-merged-dpo-model> \
    --batch 4 --chunk-size 64 --workers 4
  ```
  (On PyTorch/vLLM GPUs, generate one greedy completion per `dev.jsonl` row, score via `cadrl.verifier.Verifier(Path("data/refs")).score_many(...)`, and write the same per-prompt JSONL schema.)

### Required artifacts to hand back for the study comparison

Save everything under `runs/dpo_<backend>/<run_name>/` (excluding any private `tinker://` paths from git):

1. **`config.json`** — exact hyperparameters, `dpo_beta`, LR, batch size, epochs, LoRA rank, reward margin `Δr`, and backend.
2. **`rollouts.jsonl`** — all scored rollouts (so total `verifier_calls` is auditable).
3. **`pairs.jsonl` + pair stats** — `n_prompts_sampled`, `verifier_calls`, `n_pairs_total`, `n_valid_vs_valid`, `n_valid_vs_invalid`, mean/median `Δr`.
4. **`metrics.jsonl`** — per-step DPO loss, chosen/rejected reward margins, implicit accuracy (`chosen_logp - chosen_ref > rejected_logp - rejected_ref`), `train_tokens`, wall-clock time.
5. **Full `dev` per-prompt eval JSONL (`439` lines)** matching `runs/eval/grpo_dev_full/step20.jsonl` (`row_id`, `text`, `status`, `valid`, `iou`, `d`, `cd_cadcoder`, `reward`), plus summary table comparing:
   - `DPO` vs. `SFT` (paired bootstrap 95% CI on `pass@1` and `strict_pass@1`)
   - `DPO` vs. `GRPO step 20` (paired bootstrap 95% CI using `runs/eval/grpo_dev_full/step20.jsonl`)
6. **Best DPO weights** — exported as a Hugging Face adapter or merged `bfloat16` model so we can run the final locked `test.jsonl` (882 prompts) evaluation alongside Base, SFT, GRPO, and GPT-6.2 Sol.

---

## 7. Key Files for Claude to Read First

- `.agents/tasks/todo.md` — full experiment design, metric definitions, and Phase 5 (DPO) checklist.
- `.claude/skills/tinker/SKILL.md` — Tinker SDK v0.42.0 + `tinker-cookbook` v0.8.0 patterns and gotchas.
- `src/cadrl/train/grpo_tinker.py` — reference RL loop showing exact prompt tokenization, Tinker sampling, local verifier scoring, budget accounting, and logging.
- `src/cadrl/verifier.py` & `src/cadrl/geometry.py` — verifier and hybrid reward (`β = 7.0`).
- `src/cadrl/data/dataset.py` & `src/cadrl/program.py` — `SYSTEM_PROMPT`, chat formatting, and fenced-code extraction contract.
- `scripts/mlx_lora_to_tinker.py` — MLX → Tinker PEFT conversion & upload.
- `scripts/export_sft_hf.py` — MLX → merged Hugging Face `bfloat16` export (for TRL / vLLM / PyTorch).
- `scripts/eval_tinker_dev.py` & `src/cadrl/eval/run_eval.py` — full-split evaluation & paired bootstrap CIs.
