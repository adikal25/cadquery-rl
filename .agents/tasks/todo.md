# Project plan — RL for small-model CadQuery generation

Source of truth for scope and progress. Background research: `reports/RL for small CAD code models.md`.

## Experiment design

- [x] Set the comparison to one ~4B base model, one SFT checkpoint, and two post-SFT branches (DPO and GRPO).
- [x] Define the shared verifier budget, first-attempt success rule, and frontier baseline.
- [ ] Pin the exact ~4B model and revision, backend, adapter settings, training budget, and decoding settings. Verify the backend supports both branches from the same SFT checkpoint. Tinker remains a candidate, subject to model availability and a working DPO path.
- Data comes from `gudo7208/CAD-Coder` (`cad_data_train_high.json`, 8,177 pairs before filtering). Use disjoint, geometrically deduplicated splits and direct CadQuery code output.
- The verifier assigns 0 to invalid outputs. Valid outputs receive `0.1 + 0.7·IoU + 0.2·exp(-β·CD/diag_gt)`. This score ranks training candidates. Evaluation success requires a valid solid and volumetric IoU ≥ 0.90.

## Phase 0 — Repo and environments (Mac, no GPU)
- [ ] `pyproject.toml` with uv; package `cadrl/`; ruff + pytest + pyright
- [ ] Pin trainer dependencies after backend selection. Pin the verifier environment (Python 3.11, CadQuery, numpy<2, manifold3d, trimesh).
- [ ] Pydantic config models (`DataConfig`, `RewardConfig`, `SFTConfig`, `DPOConfig`, `GRPOConfig`, `EvalConfig`) loaded from YAML
- [ ] Confirm cadquery installs and runs on the Mac (arm64)

## Phase 1 — Verifier and reward (Mac) ← most important phase
- [ ] Sandboxed executor: `forkserver` with cadquery preloaded, one child per program, hard timeout with SIGKILL on the process group, memory rlimit, empty temp dir as cwd, no access to reference files
- [ ] OCCT single-thread setup before cadquery import (avoids segfaults and hangs)
- [ ] Strict validity check: non-empty `result`, at least one solid, valid B-Rep, positive volume, no stray 2D faces
- [ ] Tessellate → `manifold3d` volume IoU (no scale or rotation normalization; prompts give absolute coordinates)
- [ ] Chamfer distance on sampled surface points, normalized by the reference bounding-box diagonal
- [ ] `reward()` combines the two as defined in the experiment design
- [ ] Adversarial tests: infinite loop, `import os`/file reads, memory bomb, `sys.exit`, empty result, 2D sketch only, huge output, syntax error
- [ ] Throughput benchmark: programs per second on the Mac and in the selected training environment

## Phase 2 — Data (Mac)
- [ ] Download `cad_data_train_high.json`; parse into a Pydantic `CadSample`
- [ ] Run every reference program through the verifier; drop the ones that fail; cache reference meshes and point clouds
- [ ] Dedup: exact `model_path`, normalized code hash, then geometric clustering (CD < 3e-4); a whole cluster goes into one split
- [ ] Disjoint split, stratified by code length and number of extrudes: SFT ~4.8k / post-SFT ~2k / dev ~450 / test ~900
- [ ] Lock test: write a hash manifest; eval code refuses to run on test without `--final`
- [ ] Token-length stats to set max prompt and completion lengths

## Phase 3 — RL environment and eval harness (Mac, CPU)
- [ ] `CadQueryEnv`: `reset()` samples a prompt from a split, `step(program)` returns reward plus verifier info (the Type 1 environment deliverable)
- [ ] Prompt template and code extraction (fenced block → program)
- [ ] Eval runner: generations → verifier → metrics, bootstrap confidence intervals, per-sample JSONL
- [ ] Run GPT‑6.2 Sol on dev through its API, with zero-shot and three-shot results reported separately. Draw few-shot examples from the training split.

## Phase 4 — Base and shared SFT checkpoint
- [ ] Evaluate the 4B base model zero-shot on dev.
- [ ] Train SFT with token cross-entropy on assistant completion tokens, masking the prompt. Train for at most two epochs and checkpoint every half epoch.
- [ ] Select one SFT checkpoint on dev for both branches. Record pass@1, pass@8, and output entropy.
- [ ] Run a calibration probe on the post-SFT training pool to inspect reward spread and set the DPO minimum preference margin. Use a shared eligible prompt pool for both branches.

## Phase 5 — DPO
- [ ] Sample eight programs per prompt from the shared SFT checkpoint. Score each with the shared verifier and form chosen/rejected pairs with a reward difference above the dev-selected margin.
- [ ] Train with pairwise DPO loss using the frozen SFT checkpoint as the reference. Reuse cached pairs within the recorded training-token budget.
- [ ] Log pair counts, reward margins, training tokens, and compute. Checkpoint and verify resume.

## Phase 6 — GRPO
- [ ] Sample eight programs per prompt from the current policy and refresh rollouts as it updates.
- [ ] Compute each completion’s advantage as its reward minus its group mean. Apply it to sampled completion tokens and use a clipped policy loss. Groups with equal rewards yield zero advantage.
- [ ] Match DPO’s verifier-call budget. Count every sampled completion scored, including parse failures, invalid programs, and tied groups. Log any calibration calls separately and record training tokens and compute for both methods.
- [ ] Log zero-variance group share, valid-solid rate, IoU, entropy, completion length, and clip fraction. Checkpoint and verify resume.

## Phase 7 — Final evaluation
- [ ] Evaluate the 4B base, SFT, SFT+DPO, SFT+GRPO, and GPT‑6.2 Sol zero-shot on the same locked test prompts with the same output contract and verifier.
- [ ] Headline first-attempt pass@1. Generate one program per prompt with a fixed, recorded decoding configuration and no retries or verifier feedback. Count a pass only when the solid is valid and volumetric IoU ≥ 0.90 in the specified coordinates.
- [ ] Report valid-solid rate, mean IoU with invalid outputs scored as zero, valid-only median normalized Chamfer distance, and secondary pass@8 using eight independent attempts per prompt.
- [ ] Report paired prompt-level pass@1 differences with bootstrap confidence intervals for each branch versus SFT, DPO versus GRPO, and each branch’s gap to Sol. Include failure breakdowns and qualitative renders.

## Phase 8 — Write-up
- [ ] Report: setup, environment, results, training curves, failure analysis, limitations

## Stretch
- [ ] Reward ablation on dev: IoU only vs CD only vs hybrid
- [ ] Second seed for DPO and GRPO
- [ ] Compact chain-of-thought comparison

## Main risks
- Verifier false positives (the model learns to game the reward) → strict validity checks + adversarial tests first
- All-zero-reward groups (no learning signal) → calibration probe + CD term in the reward
- Training budget overrun → keep dev sweeps short, meter verifier calls and compute, and evaluate the locked test set after freezing the protocol
