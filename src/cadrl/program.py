"""Output contract: extracting programs from completions and normalizing dataset answers.

Contract: the model answers with one fenced ```python block. The program imports
``cadquery as cq`` and assigns the final solid to a module-level variable ``result``.
"""

from __future__ import annotations

import hashlib
import io
import re
import tokenize

RESULT_VAR = "result"

_FENCE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_SHOW_RE = re.compile(r"^\s*#?\s*show_object\(.*\)\s*$", re.MULTILINE)


def extract_program(completion: str) -> str | None:
    """Return the last fenced code block, or the bare text if it looks like a program.

    Returns ``None`` when nothing program-like is present (a parse failure).
    """
    blocks = _FENCE_RE.findall(completion)
    if blocks:
        return blocks[-1].strip() + "\n"
    # An unterminated fence (e.g. truncated at max tokens) is a parse failure.
    if "```" in completion:
        return None
    text = completion.strip()
    if "import cadquery" in text:
        return text + "\n"
    return None


def rename_variable(code: str, old: str, new: str) -> str:
    """Rename NAME tokens ``old`` to ``new`` without touching strings, comments or attributes."""
    out: list[tokenize.TokenInfo] = []
    prev: tokenize.TokenInfo | None = None
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        is_attr = prev is not None and prev.type == tokenize.OP and prev.string == "."
        if tok.type == tokenize.NAME and tok.string == old and not is_attr:
            tok = tok._replace(string=new)
        out.append(tok)
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
            prev = tok
    return _untokenize_preserving_layout(code, out)


def _untokenize_preserving_layout(code: str, toks: list[tokenize.TokenInfo]) -> str:
    """Splice renamed tokens back into the source so whitespace and comments survive."""
    lines = code.splitlines(keepends=True)
    orig = list(tokenize.generate_tokens(io.StringIO(code).readline))
    # Apply replacements right-to-left per line so column offsets stay valid.
    edits = [(o.start, o.end, n.string) for o, n in zip(orig, toks, strict=True) if o.string != n.string]
    for (srow, scol), (erow, ecol), s in sorted(edits, reverse=True):
        assert srow == erow, "NAME tokens never span lines"
        line = lines[srow - 1]
        lines[srow - 1] = line[:scol] + s + line[ecol:]
    return "".join(lines)


def normalize_reference(code: str) -> str:
    """Map a CAD-Coder answer onto the output contract.

    CAD-Coder answers assign the final model to ``r`` and sometimes call ``show_object``.
    We rename ``r`` to ``result`` and drop ``show_object`` lines.
    """
    code = _SHOW_RE.sub("", code)
    code = re.sub(r"\n# Display the final model\s*$", "\n", code.rstrip()) + "\n"
    code = re.sub(r"# Assign the final model to 'r'", "# Assign the final model to 'result'", code)
    if not _uses_name(code, RESULT_VAR):
        code = rename_variable(code, "r", RESULT_VAR)
    return code.rstrip() + "\n"


def _uses_name(code: str, name: str) -> bool:
    return any(t.type == tokenize.NAME and t.string == name for t in tokenize.generate_tokens(io.StringIO(code).readline))


def normalized_code_hash(code: str) -> str:
    """Hash code with comments, blank lines and whitespace runs removed (for exact-dup detection)."""
    toks = []
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            continue
        toks.append(tok.string)
    return hashlib.sha256(" ".join(toks).encode()).hexdigest()[:16]
