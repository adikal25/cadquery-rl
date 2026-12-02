# CadQuery post-training study

This study tests how much DPO and GRPO improve text-to-CadQuery generation on a ~4B model. Both branches start from the same supervised fine-tuning (SFT) checkpoint and use the same geometry verifier and verifier-call budget.

## Final results

The table shows the planned reporting format. Evaluation scores are pending.

| Model | Pass@1 (IoU ≥ 0.70) | Strict pass@1 (IoU ≥ 0.90) | Valid-solid rate | Mean IoU |
| --- | ---: | ---: | ---: | ---: |
| ~4B base | — | — | — | — |
| ~4B + SFT | — | — | — | — |
| ~4B + SFT + DPO | — | — | — | — |
| ~4B + SFT + GRPO | — | — | — | — |
| GPT‑6.2 Sol, zero-shot | — | — | — | — |

Every model gets one attempt per prompt on the same held-out test set, without retries or verifier feedback. A pass requires a valid solid with volumetric intersection over union (IoU) at or above the threshold in the specified coordinates. Mean IoU counts invalid outputs as zero.

The headline comparison will report each branch’s pass@1 change from SFT, the difference between DPO and GRPO, and each branch’s gap to GPT‑6.2 Sol. Differences will be reported in percentage points with paired bootstrap 95% confidence intervals.

The published 7B CAD-Coder checkpoint can be added as an external baseline if evaluated on the same prompts and verifier. [Released checkpoint](https://huggingface.co/gudo7208/CAD-Coder)

[Architecture HTML](docs/architecture.html) · [Experiment plan](.agents/tasks/todo.md)

For the styled architecture diagram, open `docs/architecture.html` in a browser from your local checkout or download the file from GitHub and open it.
