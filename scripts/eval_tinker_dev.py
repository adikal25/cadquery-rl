"""Greedy pass@1 on a full split for Tinker checkpoints, with per-prompt results for paired comparison.

    PYTHONPATH=src .venv/bin/python scripts/eval_tinker_dev.py --out runs/eval/grpo_dev_full \
        sft=tinker://.../external_weights/upload step20=tinker://.../sampler_weights/step00020

A ``sampler_weights`` path is sampled directly; any other path (e.g. imported ``external_weights``)
is loaded into a training client and exported as a sampler first.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

BASE_MODEL = "Qwen/Qwen3.5-4B"
RENDERER = "qwen3_5_disable_thinking"
PASS_IOU, STRICT_IOU = 0.70, 0.90


def sampler_for(sc, path: str, name: str):
    if "/sampler_weights/" in path:
        return sc.create_sampling_client(model_path=path)
    tc = sc.create_training_client_from_state(path)
    return tc.save_weights_and_get_sampling_client(name=f"eval-{name}")


def bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=tinker://path")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("data/splits/dev.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    import tinker
    from tinker import types
    from tinker_cookbook import renderers

    from cadrl.mlx_common import prompt_tokens
    from cadrl.verifier import Verifier

    rows = [json.loads(line) for line in args.split.read_text().splitlines() if line.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    sc = tinker.ServiceClient()
    verifier = Verifier(Path("data/refs"))
    passes: dict[str, np.ndarray] = {}
    summary: dict[str, dict] = {}

    for spec in args.models:
        name, path = spec.split("=", 1)
        sampler = sampler_for(sc, path, name)
        tok = sampler.get_tokenizer()
        renderer = renderers.get_renderer(RENDERER, tok)
        sp = types.SamplingParams(max_tokens=args.max_tokens, temperature=0.0, stop=renderer.get_stop_sequences(), seed=0)
        futs = [sampler.sample(prompt=types.ModelInput.from_ints(prompt_tokens(tok, r["prompt"])), num_samples=1, sampling_params=sp) for r in rows]
        texts = []
        for f in futs:
            msg, _ = renderer.parse_response(f.result().sequences[0].tokens)
            texts.append(renderers.get_text_content(msg))
        scores = verifier.score_many([(t, r["row_id"]) for t, r in zip(texts, rows, strict=True)], workers=args.workers)
        with (args.out / f"{name}.jsonl").open("w") as fh:
            for r, t, s in zip(rows, texts, scores, strict=True):
                fh.write(json.dumps({"row_id": r["row_id"], "text": t, **json.loads(s.to_json())}) + "\n")
        p = np.array([s.valid and s.iou >= PASS_IOU for s in scores], dtype=float)
        passes[name] = p
        summary[name] = {
            "path": path,
            "n": len(rows),
            "pass@1": float(p.mean()),
            "strict_pass@1": float(np.mean([s.valid and s.iou >= STRICT_IOU for s in scores])),
            "valid_rate": float(np.mean([s.valid for s in scores])),
            "mean_iou": float(np.mean([s.iou for s in scores])),
        }
        print(name, json.dumps(summary[name]), flush=True)

    names = list(passes)
    if len(names) > 1:
        base = names[0]
        for other in names[1:]:
            lo, hi = bootstrap_diff(passes[other], passes[base])
            summary[other][f"pass@1_minus_{base}"] = float(passes[other].mean() - passes[base].mean())
            summary[other][f"pass@1_minus_{base}_ci95"] = [lo, hi]
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
