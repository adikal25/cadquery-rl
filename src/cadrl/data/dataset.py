"""CAD-Coder dataset loading and the prompt/answer format shared by every model."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, field_validator

DATASET_REPO = "gudo7208/CAD-Coder"
DATASET_FILE = "cad_data_train_high.json"
DATASET_REVISION = "cd71610"
_PROMPT_PREFIX = "Please based on the following description, create a CAD-Query Code to generate a model:\n"

SYSTEM_PROMPT = (
    "You write CadQuery (Python) programs that build 3D CAD parts from text descriptions. "
    "Reply with exactly one ```python code block and nothing else. "
    "The program must `import cadquery as cq` and assign the final solid to a variable named `result`. "
    "Use the exact coordinates and dimensions given in the description; do not rescale or recenter the part."
)


class CadSample(BaseModel):
    row_id: str
    model_path: str
    prompt: str  # description only, without CAD-Coder's instruction prefix
    answer: str  # raw CAD-Coder answer (normalize with cadrl.program.normalize_reference)

    @field_validator("prompt", "answer")
    @classmethod
    def _nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("empty field")
        return v


def load_samples(path: Path) -> list[CadSample]:
    rows = json.loads(Path(path).read_text())
    out = []
    for row in rows:
        msgs = row["messages"]
        if [m["role"] for m in msgs] != ["user", "assistant"]:
            raise ValueError(f"unexpected roles in {row['model_path']}")
        prompt = msgs[0]["content"]
        prompt = prompt[len(_PROMPT_PREFIX) :] if prompt.startswith(_PROMPT_PREFIX) else prompt
        mp = row["model_path"]
        out.append(CadSample(row_id=mp.removesuffix(".pth"), model_path=mp, prompt=prompt.strip(), answer=msgs[1]["content"]))
    if len({s.row_id for s in out}) != len(out):
        raise ValueError("duplicate model_path")
    return out


def chat_messages(prompt: str, answer_code: str | None = None) -> list[dict[str, str]]:
    """The shared chat format: system + user description (+ fenced assistant answer for SFT)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    if answer_code is not None:
        msgs.append({"role": "assistant", "content": f"```python\n{answer_code.rstrip()}\n```"})
    return msgs
