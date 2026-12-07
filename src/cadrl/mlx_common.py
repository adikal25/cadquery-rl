"""MLX model loading and the exact token layout shared by SFT, sampling and eval.

Qwen3.5 is a hybrid thinking model. Every prompt is rendered with ``enable_thinking=False``,
which ends the generation prompt with an empty ``<think>\\n\\n</think>\\n\\n`` block, so the
model answers with code directly. SFT examples are that prompt plus the fenced answer and
``<|im_end|>``, with loss only on the answer tokens.
"""

from __future__ import annotations

from pathlib import Path

from cadrl.data.dataset import chat_messages

DEFAULT_MODEL = Path("data/models/Qwen3.5-4B")


def load(model_path: Path | str = DEFAULT_MODEL, adapter_path: Path | str | None = None):
    from mlx_lm import load as mlx_load

    return mlx_load(str(model_path), adapter_path=str(adapter_path) if adapter_path else None)


def prompt_tokens(tokenizer, prompt: str) -> list[int]:
    return tokenizer.apply_chat_template(
        chat_messages(prompt), add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=False
    )


def sft_example(tokenizer, prompt: str, answer_code: str) -> tuple[list[int], int]:
    """(tokens, offset): loss is applied to tokens[offset:] (the assistant answer)."""
    p = prompt_tokens(tokenizer, prompt)
    full = tokenizer.apply_chat_template(
        chat_messages(prompt, answer_code), enable_thinking=False, tokenize=True, return_dict=False
    )
    if full[: len(p)] != p:
        raise ValueError("chat template: prompt is not a prefix of the full conversation")
    # Drop anything after the assistant turn's <|im_end|> (e.g. a trailing newline).
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    last = len(full) - 1 - full[::-1].index(end)
    return full[: last + 1], len(p)
