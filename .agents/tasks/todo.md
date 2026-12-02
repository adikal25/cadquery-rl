# Project plan — RL for small-model CadQuery generation

Source of truth for scope and progress. Background research: `reports/RL for small CAD code models.md`.

## Experiment design

- [x] Set the comparison to one ~4B base model, one SFT checkpoint, and two post-SFT branches (DPO and GRPO).
- [x] Define the shared verifier budget, first-attempt success rule, and frontier baseline.
- [ ] Pin the exact ~4B model and revision, backend, adapter settings, training budget, and decoding settings. Verify the backend supports both branches from the same SFT checkpoint. Tinker remains a candidate, subject to model availability and a working DPO path.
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
- [ ] `pyproject.toml` with uv; package `cadrl/`; ruff + pytest + pyright
- [ ] Pin trainer dependencies after backend selection. Pin the verifier environment (Python 3.11, CadQuery, numpy<2, manifold3d, trimesh).
- [ ] Pydantic config models (`DataConfig`, `RewardConfig`, `SFTConfig`, `DPOConfig`, `GRPOConfig`, `EvalConfig`) loaded from YAML
- [ ] Confirm cadquery installs and runs on the Mac (arm64)

## Phase 1 — Verifier and reward (Mac) ← most important phase
- [ ] Sandboxed executor: `forkserver` with cadquery preloaded, one child per program, hard timeout with SIGKILL on the process group, memory rlimit, empty temp dir as cwd, no access to reference files
- [ ] OCCT single-thread setup before cadquery import (avoids segfaults and hangs)
- [ ] Strict validity check: non-empty `result`, at least one solid (valid non-degenerate multi-solid compounds allowed), valid B-Rep, positive volume per solid, reject inverted/inside-out solids (`BRepClass3d_SolidClassifier` / positive signed volume), no stray 2D faces
- [ ] Tessellate → `manifold3d` volume IoU (no scale or rotation normalization; prompts give absolute coordinates)
- [ ] Chamfer distance on sampled surface points: compute both unsquared `d = CD_unsquared / diag_gt` (for diagnostics and provisional hybrid reward) and `CAD-Coder` squared unit-box CD `×10³` (for reporting comparison)
- [ ] `reward()` combines the two as defined in the experiment design
- [ ] Adversarial tests: infinite loop, `import os`/file reads, memory bomb, `sys.exit`, empty result, 2D sketch only, huge output, syntax error
- [ ] Throughput benchmark: programs per second on the Mac and in the selected training environment

## Phase 2 — Data (Mac)
- [x] Audit the schema at CAD-Coder revision `cd71610`. All 8,177 rows have one prompt, one synthesized CadQuery answer, and a unique `model_path`. The JSON supplies neither meshes nor preference or reward labels.
- [ ] Pin the dataset revision and validate the two message roles and `model_path` in a Pydantic `CadSample`.
- [x] Check raw original geometry as a reference (2026-12-02). All 8,177 `model_path` IDs resolve to DeepCAD `cad_json` files, but raw files are in real-world units at arbitrary positions. Prompts are normalized (longest side usually 0.75) and repositioned with a per-part scale (median 1.5×, p5–p95 0.17×–15×). Only 1,665 originals are centred at the origin. Example `00357061`: original r=0.0031, h=0.1143, centred; prompt r=0.0204, h=0.75, centre (0.0204, 0.0204); IoU against the raw file would be 0. Decision: do not use raw original geometry as the reference.
- [ ] Build references from the supplied CadQuery answers (they share the prompt's frame). Execute all 8,177 under `cadquery==2.3.1` and `numpy<2`. Drop rows that fail to execute or fail strict validity.
- [ ] Drop rows where the executed answer's bounding box disagrees with the length/width/height stated in the prompt. Log every dropped row and its reason.
- [ ] Optional cross-check: scale and translate each original DeepCAD shape to the answer's bounding box, compare shapes, and flag rows that still differ.
- [ ] Cache surviving reference meshes and point clouds with provenance (dataset revision, row ID, CadQuery version, code hash).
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
- [ ] Run a shared pilot on a small slice of the post-SFT training pool. Draw eight programs per prompt from the frozen SFT checkpoint and keep per-attempt validity, IoU, normalized Chamfer distance, and reward.
- [ ] Report the share of prompts with a clear DPO pair, the share with nonzero GRPO reward variance, the share with two valid candidates that differ meaningfully in IoU, and the share of valid candidates with `IoU == 0`. Break out all-invalid groups and check how often valid-vs-valid reward rankings agree with IoU. Use the pilot to set the minimum preference margin, calibrate `β = clip(ln(2)/median(d_valid), 3.0, 15.0)` once, and estimate how much usable data each branch gets at the same verifier budget.

## Phase 5 — DPO
- [ ] Sample eight programs per prompt from the shared SFT checkpoint. Score each with the shared verifier and form chosen/rejected pairs above the pilot-selected margin. Track valid-vs-valid and valid-vs-invalid pairs separately.
- [ ] Train with pairwise DPO loss using the frozen SFT checkpoint as the reference. Reuse cached pairs within the recorded training-token budget.
- [ ] Log pair counts, reward margins, training tokens, and compute. Checkpoint and verify resume.

## Phase 6 — GRPO
- [ ] Sample eight programs per prompt from the current policy and refresh rollouts as it updates.
- [ ] Compute each completion’s advantage as its reward minus its group mean. Apply it to sampled completion tokens and use a clipped policy loss. Groups with equal rewards yield zero advantage.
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
