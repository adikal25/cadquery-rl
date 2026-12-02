# References

Papers we rely on. PDFs are not committed (see `.gitignore`); download them from the links into `doc/` locally.

## CME-CAD (arXiv:2512.23333)

Ke Niu, Haiyang Yu, Zhuofan Chen, Zhengtao Yao, Weitao Jia, Xiaodong Ge, Jingqun Tang, Benlei Cui, Bin Li, Xiangyang Xue. *CME-CAD: Heterogeneous Collaborative Multi-Expert Reinforcement Learning for CAD Code Generation.* arXiv:2512.23333, 29 Dec 2025. https://arxiv.org/abs/2512.23333

Local copy: `doc/cme-cad-2512.23333.pdf` (`curl -L -o doc/cme-cad-2512.23333.pdf https://arxiv.org/pdf/2512.23333v1`)

Checked against the paper (v1):

- Task: CadQuery code from three-view engineering drawings plus an instruction, not text alone. Not directly comparable to our text-to-CadQuery setup.
- Model: "Qwen3-4B-Instruct" (§4.1), cited with the same reference as Qwen3-VL, so likely the vision-language 4B variant. The paper does not say which.
- RL: GRPO keeping only positive advantages, 4 rollouts per prompt, 8× H100. Reward is format × exec × (IoU + work-plane term).
- Results (Table 2, IoU): single-expert SFT 38.08–44.02%; single-expert SFT+GRPO 49.29–53.42%; full multi-expert method 75.06–80.71%. Most of the gain over GRPO comes from the multi-expert method.
