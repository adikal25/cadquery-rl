# CadQuery post-training study

This study tests how much DPO and GRPO improve text-to-CadQuery generation on a ~4B model. Both branches start from the same supervised fine-tuning (SFT) checkpoint and use the same geometry verifier and generate 5,120 training candidates each.

**[Final report (PDF)](output/pdf/CadQuery-RL.pdf)** · [Short Markdown version](reports/results.md) · [View the executed notebook and plots](notebooks/experiments.ipynb)

## Reproduce the results

Download and extract the [GitHub source ZIP](https://github.com/adikal25/cadquery-rl/archive/refs/heads/main.zip) or clone the repository. From the extracted repository root, run this command with [uv](https://docs.astral.sh/uv/getting-started/installation/) installed.

```sh
uv run --locked reproduce.py
```

The first run downloads Python if needed and installs the locked analysis dependencies in an isolated environment. No API keys, GPU, CAD installation or separate dataset download are needed. Open **`results.html`** in your browser for the tables, training curves and failure analysis. The command also prints the numbers in the terminal.

The notebook reads the committed predictions and verifier scores, checks that all seven evaluations cover the same 439 distinct prompts, and compares metrics and paired intervals with [the saved comparison](runs/eval/dpo_run1b_dev_full/comparison.json). A mismatch stops the run. For a quick check, SFT, DPO and GRPO should solve **406, 407 and 417** prompts respectively.

### Re-check the scores themselves

The command above takes the saved scores as given. To measure the geometry again, run:

```sh
uv run --locked --no-editable python rescore.py
```

This installs the full CAD environment and downloads the 439 dev reference solids from the pinned public dataset (no login needed). It then executes the saved SFT, DPO and GRPO programs in the sandbox and stops with an error if any validity, pass or IoU value differs. Add `--all` to cover all seven checkpoints. It needs no API key or GPU and generates no new model outputs.

## Results (dev split)

`Qwen/Qwen3.5-4B` with LoRA, 439 dev prompts, greedy decoding, one attempt per prompt with no retries or verifier feedback. Both RL branches start from the same SFT checkpoint and generate 5,120 candidates each. DPO rescored those candidates after a sandbox fix, adding 5,120 verifier executions.

| Model | Pass@1 (IoU ≥ 0.70) | Strict pass@1 (IoU ≥ 0.90) | Valid-solid rate | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| ~4B + SFT | 92.5% | 90.4% | 97.9% | 0.9324 |
| ~4B + SFT + DPO (step 20, best) | 92.7% | 90.7% | 97.9% | 0.9345 |
| ~4B + SFT + GRPO (step 20) | **95.0%** | **93.4%** | **98.9%** | **0.9570** |

A pass requires a valid solid with volumetric intersection over union (IoU) at or above the threshold in the specified coordinates. Mean IoU counts invalid outputs as zero.

Paired prompt-level differences, with 10,000-resample bootstrap 95% confidence intervals:

- GRPO − SFT: **+2.5 pp** pass@1 [+0.7, +4.6]
- GRPO − DPO: **+2.3 pp** pass@1 [+0.5, +4.3]
- DPO − SFT: +0.2 pp pass@1 [−0.5, +0.9]. At every checkpoint (steps 10–38), DPO stays within 0.3 pp of SFT, and 357–389 of its 439 greedy outputs are identical to SFT's.

[`notebooks/experiments.ipynb`](notebooks/experiments.ipynb) reproduces these numbers, the training curves and the failure breakdown from the files in `runs/`.

**Scope.** The 882-prompt test split remains locked. We did not evaluate the untuned model, a frontier model, pass@8 or a second seed. Limited Anthropic API credits prevented a Claude comparison.

## Training and evaluation resources

GitHub’s source ZIP includes the scored predictions needed to reproduce the results. The separate course submission ZIP also includes the SFT, post-training and dev JSONL files in `data/splits/`. Download those splits and reference solids from the [pinned public dataset](https://huggingface.co/datasets/adikal-25/cadquery-rl-data/tree/2c6702d836757f26d3455a1002070291f2f485be). The locked test split was never used.

`reproduce.py` recomputes statistics from saved scores, and `rescore.py` recomputes the scores from saved programs. Neither generates new model outputs. The original SFT run used Apple Silicon and MLX. DPO and GRPO used Tinker and require funded access for retraining. Private Tinker checkpoints are excluded from this repository.

- [Public dataset and reference solids](https://huggingface.co/datasets/adikal-25/cadquery-rl-data) · [SFT adapter](https://huggingface.co/adikal-25/qwen3.5-4b-cadquery-sft-mlx)
- [DPO run configuration and metrics](runs/dpo_tinker/run1b) · [GRPO training logs](runs/grpo_tinker/run1) · [Dev evaluation script](scripts/eval_tinker_dev.py)
- [Historical training handoff](DPO_HANDOFF.md) · [Original experiment plan](.agents/tasks/todo.md) · [Architecture diagram](docs/architecture.html)

For the full development environment, use Python 3.11 and run `uv run --locked --no-editable pytest -q`. This installs the CAD and training dependencies separately from the analysis.
