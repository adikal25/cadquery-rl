# Does online reinforcement learning improve text-to-CadQuery generation?

**GRPO solved 417 of 439 development prompts on the first attempt.** The shared supervised model solved 406 and the best DPO checkpoint solved 407. GRPO's net gain of 11 came from 15 newly solved prompts and four regressions. These results describe one training run per method on detailed procedural prompts. The held-out test set remains unevaluated.

**CS 6367 · Final project · Adithya Kalidindi and Ke Xu**

## Introduction

A designer specifies a profile, a location and an extrusion depth. A program can encode that design by tracing individual edges or by placing a rectangle on a workplane. Either construction can produce exactly the requested part. A model trained to predict the next token sees only the construction in its training example. A geometry engine can give credit to both.

This makes computer-aided design a useful setting for studying reinforcement learning with verifiable rewards. A generated program can be executed, checked and scored without asking a person to rank its style. The designer also gets editable source code. The difficulty is that an error early in the program may surface only after the final operation. A misplaced origin can produce a perfectly valid part in the wrong place. A failed operation can prevent the verifier from observing any geometry at all.

**Research question.** Once supervised training has taught a small model to generate mostly valid code, can feedback from the resulting shapes improve its first attempt? Our hypothesis was that refreshing candidate programs during training would correct more remaining geometric errors than learning from a fixed set of preferences.

We focused on one attempt because retries introduce a second source of improvement. A system that generates eight candidates and selects one with a verifier answers a different question from a model asked to produce a usable part immediately. We used multiple candidates only during post-training.

## Related work and method choice

### Program generation as a testbed

[CAD-Coder](https://arxiv.org/abs/2505.19713) studies language-guided generation of parametric CAD code. Its public prompt and program pairs give us two complementary training signals. The text provides an example to imitate. Executing the example provides a target solid against which other constructions can be compared. Our comparison uses that dataset with a shared, smaller model and our own evaluation protocol. Scores from different prompt sets or geometry checks would be difficult to interpret alongside ours.

### Learning from fixed preferences

[Direct Preference Optimization](https://arxiv.org/abs/2305.18290) uses preferred and rejected responses to update a policy relative to a reference model. This is attractive when executing programs is expensive. We can score candidates once, inspect the resulting comparisons and reuse them across epochs. The cost is that the comparisons reflect the mistakes of the model that generated them. A prompt with eight equally good solutions offers no ranking, and a preference for valid code over broken code may say little about precise dimensions.

### Learning from fresh samples

[DeepSeekMath](https://arxiv.org/abs/2402.03300) introduced group relative policy optimization for mathematical reasoning. The group provides a baseline for the value of each sampled response without a separate learned critic. In CAD, each group corresponds to alternative constructions for the same part. A modest improvement on a difficult prompt can earn a positive update even when its absolute score is low.

Our implementation subtracts the group mean without dividing by the group standard deviation. This preserves differences in reward scale. It also means that groups with identical scores supply no update. Online sampling can adapt to the current policy, but it incurs repeated generation and verification costs and can lose its training signal as groups converge.

## Experimental design

We asked a language model to turn written construction steps into Python that builds a CadQuery solid. Many programs can describe the same part, so we scored the resulting geometry against the solid built by the reference program. Placement matters. A correctly shaped part in the wrong position can have zero overlap.

We started with the [CAD-Coder high-quality subset](https://huggingface.co/datasets/gudo7208/CAD-Coder/blob/cd71610/cad_data_train_high.json). The [split record](../.agents/tasks/todo.md) documents filtering, code deduplication and grouping of geometrically similar shapes. Entire groups stayed together across supervised training (4,703 examples), post-training (1,959), development (439) and test (882). The largest clusters of simple shapes fell in supervised training, so the splits differ in difficulty.

### Environment and feedback

The policy observes a procedural prompt and emits a Python completion. The sandbox extracts the program and attempts to build a valid solid. A syntactically correct response can still fail during execution, solid validation or mesh generation. We count these outcomes as failures. This prevents a model from improving its reported overlap by producing fewer scorable shapes.

For a valid result, volumetric IoU is the intersection volume divided by the union volume. We preserve the requested coordinate frame. The second signal, normalized Chamfer distance, averages nearest-surface distances in both directions and scales them by the reference bounding-box diagonal. This distance can distinguish two candidates even when neither intersects the target.

The training reward is zero for invalid outputs. For valid outputs we add a validity bonus of 0.10, an overlap term of 0.70 × IoU and a surface term of 0.20 × exp(−βd), where d is normalized Chamfer distance. At perfect overlap and zero distance the reward is one. The continuous reward can distinguish two candidates on the same side of the evaluation threshold.

### What the benchmark measures

The target is the solid produced by the supplied answer in the prompt's coordinate frame. A prompt and answer that share an error can therefore reward a construction a designer would reject. Volume overlap also says little about editability, feature history or the importance of a small hole. These limitations matter when interpreting high pass rates.

## Training protocol

Both branches started from the same [Qwen3.5-4B LoRA adapter](https://huggingface.co/adikal-25/qwen3.5-4b-cadquery-sft-mlx) after 1.5 epochs of supervised fine-tuning (SFT) on MLX. We used Tinker for post-training. The [verifier](../src/cadrl/verifier.py) gave invalid outputs zero reward and scored valid geometry using volumetric intersection over union (IoU) and surface distance.

- **Direct preference optimization (DPO)** sampled eight programs per prompt from the frozen SFT model. We ranked candidates by reward, required a margin of 0.05 and trained against the SFT reference for two epochs. We evaluated steps 10, 20, 30 and 38. Step 20 had the highest dev pass rate.
- **Group relative policy optimization (GRPO)** refreshed samples as the model changed. It compared each candidate with its group of eight and updated the policy on 32 groups per step. We used the checkpoint after 20 updates to match DPO's candidate count.

Both branches generated **5,120 training candidates**. DPO also [rescored the same candidates](../runs/dpo_tinker/run1b/rescore_report.json) after verifier failures, adding 5,120 executions without generating more programs. The comparison controls the number of samples. Total verifier work, training tokens and compute differed.

### Hyperparameters and selection

The [SFT configuration](../configs/sft.yaml) uses rank-32 LoRA, an effective batch of 16 and a learning rate of 0.0002. DPO sampled at temperature 1 with a 1,536-token cap. We used a preference coefficient of 0.1, a peak learning rate of 0.000005 and 16 pairs per update. GRPO used a clipped probability ratio with bounds 0.8 and 1.2. These are the settings of the reported runs. We did not conduct a systematic hyperparameter search.

![DPO training. The dashed line marks the loss for equal preference odds.](figures/dpo.png)

The final DPO batch ranked 15 of 16 pairs correctly. This measures performance on training preferences. Whether the model also changes its greedy answer on unseen prompts requires a separate evaluation.

## First-attempt results

Each model produced one greedy response per dev prompt without retries or verifier feedback. Passing required a valid solid with IoU ≥ 0.70. The strict threshold was 0.90. Invalid responses contributed zero to mean IoU.

| Model | Pass | Strict pass | Valid solid | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| SFT | 406 (92.5%) | 397 (90.4%) | 430 (97.9%) | 0.9324 |
| SFT + DPO | 407 (92.7%) | 398 (90.7%) | 430 (97.9%) | 0.9345 |
| SFT + GRPO | 417 (95.0%) | 410 (93.4%) | 434 (98.9%) | 0.9570 |

We resampled the 439 prompts with replacement 10,000 times (seed 0), keeping predictions paired across models. The 95% bootstrap intervals below describe variation across prompts for these checkpoints. They exclude variation across training seeds and uncertainty from checkpoint selection.

| Difference in pass rate | Percentage points | 95% interval |
| --- | ---: | ---: |
| GRPO − SFT | +2.5 | +0.7 to +4.6 |
| GRPO − DPO | +2.3 | +0.5 to +4.3 |
| DPO − SFT | +0.2 | −0.5 to +0.9 |

![Development pass rates. The vertical scale starts at 85% to show small differences.](figures/dev.png)

GRPO step 30 used 7,680 candidates. It also passed 417 prompts and gained one strict pass over step 20. We kept step 20 for the main comparison because the additional 2,560 candidates did not fit the shared budget.

## What changed?

GRPO reduced valid but geometrically incorrect outputs from 24 to 17 and invalid outputs from nine to five. The following cases can be inspected by searching for the row ID in the [SFT](../runs/eval/dpo_run1b_dev_full/sft.jsonl), [DPO](../runs/eval/dpo_run1b_dev_full/dpo_step20.jsonl) and [GRPO](../runs/eval/grpo_dev_full/step20.jsonl) files.

| Row ID | Observed difference | IoU, SFT → DPO → GRPO |
| --- | --- | --- |
| `00005193` | SFT chained relative circle centers. DPO placed each circle from a common workplane. | 0.167 → 1.000 → 0.167 |
| `00868989` | The prompt asks for an offset of 0.0405 and an extrusion in the opposite direction. SFT applied the offset but extruded the wrong way, so its solid sits directly above the target. GRPO omitted both steps, which cancel out. | 0.000 → 0.000 → 1.000 |
| `00183762` | GRPO changed several profile vertices, including a height of 0.025 to 0.225. The resulting solid was valid but fell below the pass threshold. | 0.714 → 0.714 → 0.500 |

DPO corrected two SFT failures and introduced one. Its step-20 output text was identical to SFT on 370 prompts. The [pair statistics](../runs/dpo_tinker/run1b/pair_stats.json) suggest one possible explanation. Of 640 groups, 321 yielded no pair before length filtering. Ten more pairs exceeded the length limit. Only 97 of the remaining 309 pairs compared two valid shapes. The rest favored a valid output over an invalid one, a distinction SFT already handled well on dev. An experiment varying pair selection could test this explanation.

![GRPO training. The dashed line marks step 20. Later steps exceed the comparison budget.](figures/grpo.png)

Rollout pass rate reflects sampled programs on changing training prompts. It can fluctuate even as greedy evaluation improves. The zero-variance curve measures how often all eight candidates receive the same reward, leaving no relative preference for that update.

## Conclusions

The study supports the hypothesis for these checkpoints. Online training produced eleven additional first-attempt successes over SFT. Seven of the net improvements came from reducing the number of valid shapes below the overlap threshold and four from reducing invalid outputs. The improvement persisted at a stricter threshold, where GRPO solved thirteen more prompts than SFT.

The preference model learned to rank training pairs, but its dev gain amounted to one prompt. Its confidence interval includes both small improvements and small regressions. These results leave open whether a different preference dataset would perform better. Sampling specifically from prompts with multiple valid but geometrically distinct answers would provide a more targeted test.

The experiment changes the sampling strategy and objective together. It cannot isolate which caused the improvement. A useful follow-up would train a preference model on periodically refreshed pairs while keeping the number of generated candidates fixed. That would test whether updating the candidate distribution closes the observed gap.

## Reproduction and next steps

Follow the [README](../README.md) to recompute the results from saved predictions and verifier scores. The [analysis notebook](../notebooks/experiments.ipynb) includes the training curves. For the SFT baseline use the evaluation saved alongside DPO, since the earlier GRPO directory contains a different SFT evaluation. The [comparison file](../runs/eval/dpo_run1b_dev_full/comparison.json) records the checkpoint sweep.

This analysis does not retrain the models. Running `uv run --locked --no-editable python rescore.py` executes the saved programs again and checks every saved validity and IoU value. We did not evaluate the untuned model, an external API baseline, pass@8 or another training seed. Limited Anthropic API credits constrained external evaluation. To assess generalization, we would freeze checkpoint selection, repeat training with independent seeds and evaluate on the locked test split. A separate evaluation on less prescriptive design requests would test whether the gains extend beyond procedural instructions.


**Reproduction command** — From the [project repository](https://github.com/adikal25/cadquery-rl), run `uv run --locked reproduce.py`. The generated HTML includes the checkpoint sweep, paired intervals, training plots and failure counts. The [public data](https://huggingface.co/datasets/adikal-25/cadquery-rl-data) include the training and development splits.
