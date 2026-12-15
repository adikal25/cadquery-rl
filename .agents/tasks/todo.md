# Project plan — RL for small-model CadQuery generation

Historical plan. See [final results](../../reports/results.md) for the completed study. Background research: `reports/RL for small CAD code models.md`.

## Experiment design

- [x] Set the comparison to one ~4B base model, one SFT checkpoint, and two post-SFT branches (DPO and GRPO).
- [x] Define the shared verifier budget, first-attempt success rule, and frontier baseline.
- [x] Pin the model and backend (2026-12-02): `Qwen/Qwen3.5-4B` at revision `851bf6e8`, thinking disabled, trained locally with MLX (`mlx-lm` 0.32.2) on an M4 Pro (48 GB). Tinker was dropped. LoRA rank 32, scale 2.0 (alpha/rank), all 32 layers. SFT: effective batch 16 (micro-batch 2 × accumulation 8), AdamW 2e-4 with 3% warmup and cosine decay to 2e-5, 2 epochs, max 2,048 tokens. Eval decoding: greedy pass@1, temperature 1.0 for pass@k, max 1,536 new tokens. DPO and GRPO need custom MLX loops.
- Qwen3.5 linear attention: in training mode, `mlx-lm` falls back to a per-token loop (~12 tok/s, out of memory). `src/cadrl/gated_delta_chunked.py` patches in a chunked gated-delta form (chunk 32, forward substitution), tested against the reference for outputs and gradients. Measured throughput is ~140 tok/s with gradient checkpointing (compute-bound), about 6.7 h per SFT epoch.
- [x] Finalize the training reward function: lenient hybrid reward (`0` invalid; `0.10 + 0.70·IoU + 0.20·exp(-β·d)` valid, where `d` is unsquared symmetric mean Euclidean CD divided by `diag_gt` on fixed-seed 4,096 surface points, default `β = 7.0`, calibrated once on the Phase 4 pilot as `clip(ln(2)/median(d_valid), 3.0, 15.0)`).
- Data comes from `gudo7208/CAD-Coder` (`cad_data_train_high.json`, 8,177 pairs before filtering). Use disjoint, geometrically deduplicated splits and direct CadQuery code output.
- Training reward and evaluation (finalized): training reward is `0` for invalid outputs and `0.10 + 0.70·IoU + 0.20·exp(-β·d)` for valid solids (smooth everywhere, no step jump), where `d` is **unsquared** symmetric mean Euclidean Chamfer distance divided by `diag_gt` on fixed-seed 4,096 uniform surface points (dimensionless; default `β = 7.0`, calibrated once on the Phase 4 pilot as `clip(ln(2)/median(d_valid), 3.0, 15.0)`). Evaluation headline `pass@1` requires a valid solid and volumetric **`IoU ≥ 0.70`** in specified coordinates, with **`IoU ≥ 0.90`** reported alongside as a strict secondary pass rate.

## Metric definitions

- `pass@1` (headline): valid solid and volumetric **`IoU ≥ 0.70`** in specified coordinates on 1 fixed-decoding attempt, with no retries or verifier feedback.
- `Strict pass@1 (IoU ≥ 0.90)`: secondary pass rate using the same single-attempt protocol with volumetric **`IoU ≥ 0.90`**, reported alongside headline `pass@1`.
- `Valid-solid rate`: executes within time/memory limits and passes strict B-Rep validity (≥1 solid, valid B-Rep, positive volume, not inverted, no stray 2D faces).
- `Volumetric IoU` & `Mean IoU`: `volume(G ∩ R) / volume(G ∪ R)` via `manifold3d` in specified coordinates (no rescaling or alignment), averaged across all prompts with invalid outputs scored as `0`.
- `Normalized Chamfer distance (d)`: **unsquared** symmetric mean Euclidean surface distance on fixed-seed 4,096 uniform surface points divided by `diag_gt` (dimensionless fraction of part size); report the median over valid outputs only. Never divide *squared* CD by `diag_gt`.
- `CAD-Coder comparable CD (×10³)`: **squared**, two-direction **summed** Chamfer distance on unit-box normalized shapes (matching `arXiv:2505.19713` Eq. 2), computed from the same surface point samples for paper comparison only.
- `pass@8`: 8 independent attempts per prompt; passes if any attempt achieves a valid solid with `IoU ≥ 0.70` (with strict `IoU ≥ 0.90` reported alongside as a secondary pass rate).
- `Paired pass@1 difference`: prompt-level `pass_i(A) - pass_i(B)` with 10,000-resample bootstrap 95% CIs.

## Phase 0 — Repo and environments (Mac, no GPU)
- [x] `pyproject.toml` with uv; package `cadrl/`; ruff + pytest + pyright
- [x] Pin trainer dependencies after backend selection. Pin the verifier environment (Python 3.11, CadQuery, numpy<2, manifold3d, trimesh). `nlopt` is replaced by an import-only stub (`stubs/nlopt`) because no arm64 wheel works with numpy<2.
- [ ] Pydantic config models (`DataConfig`, `RewardConfig`, `SFTConfig`, `DPOConfig`, `GRPOConfig`, `EvalConfig`) loaded from YAML
- [x] Confirm cadquery installs and runs on the Mac (arm64)

## Phase 1 — Verifier and reward (Mac) ← most important phase
- [x] Sandboxed executor: `forkserver` with cadquery preloaded, one child per program, hard timeout with SIGKILL on the process group, memory rlimit, empty temp dir as cwd, no access to reference files
- [x] OCCT single-thread setup before cadquery import (avoids segfaults and hangs)
- [x] Strict validity check: non-empty `result`, at least one solid (valid non-degenerate multi-solid compounds allowed), valid B-Rep, positive volume per solid, reject inverted/inside-out solids (`BRepClass3d_SolidClassifier` / positive signed volume), no stray 2D faces
- [x] Tessellate → `manifold3d` volume IoU (no scale or rotation normalization; prompts give absolute coordinates)
- [x] Chamfer distance on sampled surface points: compute both unsquared `d = CD_unsquared / diag_gt` (for diagnostics and provisional hybrid reward) and `CAD-Coder` squared unit-box CD `×10³` (for reporting comparison)
- [x] `reward()` combines the two as defined in the experiment design
- [x] Adversarial tests: infinite loop, `import os`/file reads, memory bomb, `sys.exit`, empty result, 2D sketch only, huge output, syntax error
- [ ] Throughput benchmark: programs per second on the Mac and in the selected training environment

## Phase 2 — Data (Mac)
- [x] Audit the schema at CAD-Coder revision `cd71610`. All 8,177 rows have one prompt, one synthesized CadQuery answer, and a unique `model_path`. The JSON supplies neither meshes nor preference or reward labels.
- [x] Pin the dataset revision and validate the two message roles and `model_path` in a Pydantic `CadSample`.
- [x] Check raw original geometry as a reference (2026-12-02). All 8,177 `model_path` IDs resolve to DeepCAD `cad_json` files, but raw files are in real-world units at arbitrary positions. Prompts are normalized (longest side usually 0.75) and repositioned with a per-part scale (median 1.5×, p5–p95 0.17×–15×). Only 1,665 originals are centred at the origin. Example `00357061`: original r=0.0031, h=0.1143, centred; prompt r=0.0204, h=0.75, centre (0.0204, 0.0204); IoU against the raw file would be 0. Decision: do not use raw original geometry as the reference.
- [x] Build references from the supplied CadQuery answers (they share the prompt's frame). Execute all 8,177 under `cadquery==2.3.1` and `numpy<2`. Drop rows that fail to execute or fail strict validity. Answers are renamed `r` → `result` to match the output contract. 7,983 of 8,177 kept: 50 invalid solids, 11 non-manifold meshes, 6 other execution failures, 127 bounding-box mismatches.
- [x] Drop rows where the executed answer's bounding box disagrees with the length/width/height stated in the prompt. Log every dropped row and its reason.
- [ ] Optional cross-check: scale and translate each original DeepCAD shape to the answer's bounding box, compare shapes, and flag rows that still differ.
- [x] Cache surviving reference meshes and point clouds with provenance (dataset revision, row ID, CadQuery version, code hash).
- [x] Dedup: exact `model_path`, normalized code hash, then geometric clustering (CD < 3e-4); a whole cluster goes into one split. Result: 944 code-hash duplicates, 4,414 clusters. The largest clusters (517 and 302 near-identical rods and cylinders) all landed in SFT, so dev and test hold fewer of the simplest shapes.
- [x] Disjoint split, stratified by code length and number of extrudes: SFT 4,703 / post-SFT 1,959 / dev 439 / test 882
- [x] Lock test: write a hash manifest; eval code refuses to run on test without `--final`
- [x] Token-length stats to set max prompt and completion lengths. SFT examples: median 596 tokens (prompt 400, answer 208); answer p99 777; 49 examples over 2,048 are dropped from SFT.

## Phase 3 — RL environment and eval harness (Mac, CPU)
- [ ] `CadQueryEnv`: `reset()` samples a prompt from a split, `step(program)` returns reward plus verifier info (the Type 1 environment deliverable)
- [x] Prompt template and code extraction (fenced block → program)
- [x] Eval runner: generations → verifier → metrics, bootstrap confidence intervals, per-sample JSONL
- [ ] Run GPT‑6.2 Sol on dev through its API, with zero-shot and three-shot results reported separately. Draw few-shot examples from the training split.

## Phase 4 — Base and shared SFT checkpoint
- [ ] Evaluate the 4B base model zero-shot on dev.
- [ ] Train SFT with token cross-entropy on assistant completion tokens, masking the prompt. Train for at most two epochs and checkpoint every half epoch.
- [ ] Select one SFT checkpoint on dev for both branches. Record pass@1, pass@8, and output entropy.
  - 2026-12-03: chose epoch 1.5 (`runs/sft/0003480_adapters.safetensors`) by user decision; the epoch-2.0 comparison was stopped at 140/202 generations. Epoch 1.5 on the first 202 dev prompts (greedy): pass@1 91.1% (CI 87.1–94.6%), strict 89.6%, valid 97.0%, mean IoU 0.921. Still to record: pass@8 and output entropy.
- [ ] Run a shared pilot on a small slice of the post-SFT training pool. Draw eight programs per prompt from the frozen SFT checkpoint and keep per-attempt validity, IoU, normalized Chamfer distance, and reward.
- [ ] Report the share of prompts with a clear DPO pair, the share with nonzero GRPO reward variance, the share with two valid candidates that differ meaningfully in IoU, and the share of valid candidates with `IoU == 0`. Break out all-invalid groups and check how often valid-vs-valid reward rankings agree with IoU. Use the pilot to set the minimum preference margin, calibrate `β = clip(ln(2)/median(d_valid), 3.0, 15.0)` once, and estimate how much usable data each branch gets at the same verifier budget.

## Phase 5 — DPO
- [ ] Sample eight programs per prompt from the shared SFT checkpoint. Score each with the shared verifier and form chosen/rejected pairs above the pilot-selected margin. Track valid-vs-valid and valid-vs-invalid pairs separately.
- [ ] Train with pairwise DPO loss using the frozen SFT checkpoint as the reference. Reuse cached pairs within the recorded training-token budget.
- [ ] Log pair counts, reward margins, training tokens, and compute. Checkpoint and verify resume.

## Phase 6 — GRPO
- GRPO run 1 (2026-12-06, Tinker, `src/cadrl/train/grpo_tinker.py`, logs in `runs/grpo_tinker/run1/`): started from the imported SFT adapter (`$TINKER_SFT_INIT` in the local `.env`, which lacks the MLX LoRA on `linear_attn.in_proj_a`/`in_proj_b`), 32 prompts × 8 samples per step at temperature 1.0, Tinker `ppo` loss (clip 0.8/1.2), LR 2e-5, β = 7.0 (pilot skipped). Stopped by user decision at step 34 of 61 after training plateaued.
  - Full dev (439 prompts, greedy; `runs/eval/grpo_dev_full/`): SFT import 92.5% pass@1; step 20 95.0% (+2.5 pts, paired 95% CI +0.7 to +4.6); step 30 95.0% (+2.5, CI +0.5 to +4.6). Strict 90.4 → 93.4 / 93.6; valid 97.7 → 98.9 / 98.6.
  - Step 20 (5,376 verifier calls) is the GRPO checkpoint for the DPO comparison; match DPO to that budget. Step 30 (7,680 calls) is published as a private adapter at `adikal-25/qwen3.5-4b-cadquery-grpo-step30`. Both were chosen on dev, so dev numbers are optimistic; use the locked test set for reporting.
- [x] Sample eight programs per prompt from the current policy and refresh rollouts as it updates.
- [x] Compute each completion’s advantage as its reward minus its group mean. Apply it to sampled completion tokens and use a clipped policy loss. Groups with equal rewards yield zero advantage.
- [ ] Match DPO’s verifier-call budget. Count every sampled completion scored, including parse failures, invalid programs, and tied groups. Log any calibration calls separately and record training tokens and compute for both methods.
- [ ] Log zero-variance group share, valid-solid rate, IoU, entropy, completion length, and clip fraction. Checkpoint and verify resume.

## Phase 7 — Final evaluation
- [ ] Evaluate the 4B base, SFT, SFT+DPO, SFT+GRPO, and GPT‑6.2 Sol zero-shot on the same locked test prompts with the same output contract and verifier.
- [ ] Headline first-attempt pass@1. Generate one program per prompt with a fixed, recorded decoding configuration and no retries or verifier feedback. Count a pass only when the solid is valid and volumetric **`IoU ≥ 0.70`** in the specified coordinates.
- [ ] Report strict pass@1 (**`IoU ≥ 0.90`**), valid-solid rate, mean IoU with invalid outputs scored as zero, valid-only median normalized Chamfer distance, and secondary pass@8 using eight independent attempts per prompt.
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

## Final submission (excluding video)
- [x] Audit available artifacts and submission requirements
- [x] Add a single command to reproduce and verify dev results
- [x] Finish report and reconcile documentation with completed work
- [x] Verify from a clean checkout and extracted ZIP, run tests and prepare PR branch update

## GitHub verification
- [x] Check remote branches, PR access and repository status
- [x] Verify public files and reproduce from GitHub's archive
- [x] Fix repository discrepancies and confirm published changes
