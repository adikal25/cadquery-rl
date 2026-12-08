---
name: tinker
description: How to use the Tinker SDK (Thinking Machines' hosted LoRA training and sampling API) and tinker-cookbook in this repo, covering SFT, sampling, RL (GRPO-style) and DPO losses, checkpoints, and importing outside LoRA weights. Use before writing or running any code that calls `tinker` or `tinker_cookbook`, when choosing between Tinker and local MLX training, or when moving a checkpoint between them.
---

# Tinker SDK

Checked against `tinker==0.42.0` and `tinker-cookbook==0.8.0` on 2026-12-06 by reading the installed source. Re-check signatures if `uv pip show tinker` reports a different version: the SDK deprecates and renames often.

## Setup in this repo

- The project's `pyproject.toml` does **not** currently depend on tinker (it was removed when training moved to local MLX). Add it back with `export PATH=$HOME/.local/bin:$PATH && uv add tinker tinker-cookbook`, or use a scratch venv for one-off checks.
- Auth: `TINKER_API_KEY` is in `.env` (never print it). Load with `set -a && . ./.env && set +a`, or `python-dotenv`. `tinker auth login` stores a key in `~/.tinker/credentials.json` instead.
- `TINKER_MODEL` in `.env` (`Inkling-2-Mini`) is stale. The study's model is `Qwen/Qwen3.5-4B` (confirmed trainable and sampleable on 2026-12-06; there is also a `:peft:262144` long-context variant).
- Renderer: `qwen3_5_disable_thinking` (prompt ends in an empty `<think>\n\n</think>\n\n` block, the same layout as `src/cadrl/mlx_common.py`).
- LR starting point: `tinker_cookbook.hyperparam_utils.get_lr("Qwen/Qwen3.5-4B")` (was 3.375e-4 in an older cookbook version). It is a sweep start, not a tuned value.

## Discovering things

```bash
tinker model list qwen3.5        # models the org can use
tinker run list / tinker run info <run-id>
tinker checkpoint list [<run-id>] / tinker checkpoint info <id>
tinker --format json checkpoint list
```

```python
import tinker
caps = tinker.RestClient().get_server_capabilities().result()   # ServiceClient.get_server_capabilities() is deprecated
```

## Core pattern

Every client call returns an `APIFuture`: call `.result()` or `await` it. Requests on one training client run in submission order, so submit `forward_backward` and `optim_step` back to back, then wait on both. That pipelines and is much faster than waiting in between.

```python
import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.supervised.data import conversation_to_datum

BASE = "Qwen/Qwen3.5-4B"
sc = tinker.ServiceClient()
tc = sc.create_lora_training_client(base_model=BASE, rank=32, seed=0)  # train_mlp/attn/unembed default True
tok = tc.get_tokenizer()
renderer = renderers.get_renderer("qwen3_5_disable_thinking", tok)

# SFT datum: loss only on assistant tokens (weights mask the prompt).
datum = conversation_to_datum(messages, renderer, max_length=2048)
fb = tc.forward_backward([datum, ...], loss_fn="cross_entropy")
op = tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=0.0))
fb.result(); op.result()
```

`types.Datum(model_input=types.ModelInput.from_ints(tokens), loss_fn_inputs={...})`. Values may be lists, numpy arrays, torch tensors or `types.TensorData`. Known input keys and dtypes: `target_tokens` (int64), `weights`, `advantages`, `logprobs`, `clip_low_threshold`, `clip_high_threshold`, `sequence_ratio_mask` (float32).

## Built-in losses (`loss_fn=`)

`cross_entropy`, `importance_sampling`, `ppo`, `cispo`, `dro`, `gspo`, `stable_reinforce`, `custom`. Extra settings go in `forward_backward(..., loss_fn_config={...})`.

- **SFT:** `cross_entropy` with `target_tokens` + `weights`.
- **GRPO-style RL:** per token, `target_tokens`, `logprobs` (from the sampler) and `advantages` (reward minus group mean, broadcast over the completion's tokens, 0 on prompt tokens). The cookbook builds these in `tinker_cookbook/rl/data_processing.py` and **strips its `mask` key before sending** (`_remove_mask` in `rl/train.py`). `ppo` gives the clipped objective the plan calls for; per-token `clip_low_threshold` / `clip_high_threshold` inputs exist. The cookbook's RL default is `stable_reinforce`, which needs provenance spans on every datum. The `math_rl` recipe uses `importance_sampling`. Read the Tinker loss docs before choosing: the exact formulas are not in the SDK source.
- **DPO:** no built-in loss. Use `forward_backward_custom(data, loss_fn)` where `loss_fn(data, logprobs_list) -> (loss_tensor, metrics)`. Only `target_tokens` and `weights` reach the server. The reference implementation is `tinker_cookbook/preference/train_dpo.py` (`compute_dpo_loss`; reference logprobs come from a frozen sampling client via `compute_logprobs`; default `dpo_beta=0.1`).

## Sampling

```python
sampler = tc.save_weights_and_get_sampling_client(name="step-100")   # current weights
# or: sc.create_sampling_client(base_model=BASE)  /  sc.create_sampling_client(model_path="tinker://...")
prompt = renderer.build_generation_prompt(messages)
res = sampler.sample(prompt=prompt, num_samples=8,
                     sampling_params=types.SamplingParams(max_tokens=1536, temperature=1.0, top_p=1.0, top_k=-1,
                                                          stop=renderer.get_stop_sequences(), seed=0)).result()
for seq in res.sequences:          # .tokens, .logprobs, .stop_reason
    msg, _ = renderer.parse_response(seq.tokens)
```

`stop=None` keeps implicit EOS stopping; `stop=[]` disables EOS too. Keep `seq.logprobs` for the RL datum. `sampler.compute_logprobs(model_input)` scores fixed sequences (DPO reference).

## Checkpoints

- `tc.save_state(name, ttl_seconds=None)`: weights plus optimizer state, for resuming. Resume with `sc.create_training_client_from_state_with_optimizer(path)`; `create_training_client_from_state(path)` loads weights only (fresh optimizer). Use weights-only to start DPO and GRPO from the shared SFT checkpoint.
- `tc.save_weights_for_sampler(name)`: sampler weights only.
- `tc.save_weights_external(name)`: Hugging Face-format export under `tinker://<run>/external_weights/<name>`. Download with `RestClient().get_external_weights_urls(path)`, push with `tinker checkpoint push-hf <path> --repo <user/repo>`.
- `ttl_seconds` ranges from 1 h to 10 y; `None` means never expire. Clean up with `RestClient().delete_checkpoint_from_tinker_path(path)`.
- The cookbook's `checkpoint_utils.save_checkpoint_async` writes both kinds and appends to `checkpoints.jsonl` in the log dir.

## Importing weights trained elsewhere (e.g. this repo's MLX SFT adapter)

Experimental API (may change in any release), `RestClient`:

```python
rc = tinker.RestClient()
up = rc.external_weights_upload_start(base_model=BASE, lora_config=types.LoraConfig(rank=32, train_mlp=True, train_attn=True, train_unembed=True)).result()
for fname, url in up.urls.items(): url.upload(local_dir / fname)     # HTTP PUT to signed URLs before up.expires
path = rc.external_weights_upload_finish(up.upload_id).result().tinker_path
tc = sc.create_training_client_from_state(path)                    # weights only
```

The finish step **rejects anything that is not exactly what `save_weights_external` exports for that `base_model` and `lora_config`**: same file names, tensor names, shapes and target modules. To import the MLX adapter (`runs/sft/0003480_adapters.safetensors`, rank 32, scale 2.0, mlx-lm key names), first export a throwaway rank-32 Tinker LoRA with `save_weights_external`, download it, and diff its file list, tensor names and shapes against the MLX adapter. Only convert if the target modules match. Tinker trains `train_attn` / `train_mlp` / `train_unembed`, while mlx-lm's LoRA covers the linear layers it finds, including the Qwen3.5 linear-attention projections. Also map the LoRA scaling (mlx `scale` = alpha/rank) to whatever convention the export uses. If the module sets differ, retrain SFT on Tinker with the same recipe instead.

## Cookbook pieces worth reusing

- `tinker_cookbook.renderers.get_renderer(name, tokenizer)` and `model_info.get_recommended_renderer_names(model)`
- `supervised/train.py` (SFT loop with pipelining, LR schedule, evals) and `supervised/data.py` (`conversation_to_datum`)
- `rl/train.py`, `rl/data_processing.py`, `rl/problem_env.py` (single-turn reward envs), `recipes/math_rl/` (a full GRPO-style recipe with group sampling and advantage centering)
- `preference/train_dpo.py`
- `hyperparam_utils.get_lr`

## Gotchas

- Many `*_async` methods and `ServiceClient.get_server_capabilities()` are deprecated: the plain methods already return awaitable futures.
- A client-side custom loss that fails poisons the training client: it rejects all later requests, so recreate it from the last state.
- Sampling and training are billed separately. Check spend with `tinker.AdminClient().get_billing_usage(starting_on, ending_before)` before long runs (the `RestClient` version is deprecated).
- Keep the verifier local: Tinker only samples and trains, and the CadQuery sandbox (`src/cadrl/verifier.py`) scores completions on this Mac.
