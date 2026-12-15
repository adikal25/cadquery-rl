# CadQuery post-training study

This study tests how much DPO and GRPO improve text-to-CadQuery generation on a ~4B model. Both branches start from the same supervised fine-tuning (SFT) checkpoint and use the same geometry verifier and verifier-call budget.

## Results (dev split)

`Qwen/Qwen3.5-4B` with LoRA, 439 dev prompts, greedy decoding, one attempt per prompt with no retries or verifier feedback. Both RL branches start from the same SFT checkpoint and use the same 5,120-call verifier budget.

| Model | Pass@1 (IoU ≥ 0.70) | Strict pass@1 (IoU ≥ 0.90) | Valid-solid rate | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| ~4B + SFT | 92.5% | 90.4% | 97.9% | 0.932 |
| ~4B + SFT + DPO (step 20, best) | 92.7% | 90.7% | 97.9% | 0.935 |
| ~4B + SFT + GRPO (step 20) | **95.0%** | **93.4%** | **98.9%** | **0.957** |

A pass requires a valid solid with volumetric intersection over union (IoU) at or above the threshold in the specified coordinates. Mean IoU counts invalid outputs as zero.

Paired prompt-level differences, with 10,000-resample bootstrap 95% confidence intervals:

- GRPO − SFT: **+2.5 pp** pass@1 [+0.7, +4.6]
- GRPO − DPO: **+2.3 pp** pass@1 [+0.5, +4.3]
- DPO − SFT: +0.2 pp pass@1 [−0.5, +0.9]. At every checkpoint (steps 10–38), DPO stays within 0.3 pp of SFT, and 357–389 of its 439 greedy outputs are identical to SFT's.

[`notebooks/experiments.ipynb`](notebooks/experiments.ipynb) reproduces these numbers, the training curves and the failure breakdown from the files in `runs/`.

**Not run.** The base-model zero-shot and frontier-model API baselines need Anthropic API credits, which the team is currently short of. The 882-prompt test split stays locked and unevaluated, so every number above is on dev. pass@8 and a second seed are also not run.

The published 7B CAD-Coder checkpoint can be added as an external baseline if evaluated on the same prompts and verifier. [Released checkpoint](https://huggingface.co/gudo7208/CAD-Coder)

[Architecture HTML](docs/architecture.html) · [Experiment plan](.agents/tasks/todo.md)

For the styled architecture diagram, open `docs/architecture.html` in a browser from your local checkout or download the file from GitHub and open it.
