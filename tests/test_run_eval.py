"""Tests for incremental checkpoint/resume and chunked generation in run_eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from cadrl.eval import run_eval
from cadrl.verifier import Score


def _args(tmp_path: Path, **overrides) -> argparse.Namespace:
    base = {
        "name": "unit",
        "split": "dev",
        "final": False,
        "data_dir": tmp_path / "data",
        "model": "fake-model",
        "adapter": None,
        "adapter_file": None,
        "k": 1,
        "temp": 1.0,
        "max_tokens": 256,
        "batch": 2,
        "limit": None,
        "workers": 1,
        "chunk_size": 2,
        "no_resume": False,
        "_gen_only": False,
        "_chunk_ids_file": None,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_cache_roundtrip_ignores_truncated_tail_and_guards_meta(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    meta = run_eval._gen_meta(_args(tmp_path))
    rec = {
        "row_id": "0001",
        "attempts": [{"text": "code", "n_tokens": 4, "mean_logprob": -0.1, "truncated": False}],
        "gen_seconds": 1.5,
    }
    run_eval._append_cached_generations(out, meta, [rec])
    # Simulate a crash mid-write on a trailing line.
    with (out / "generations.jsonl").open("a") as f:
        f.write('{"row_id": "0002", "attempts": [')

    cached = run_eval._load_cached_generations(out, meta, resume=True)
    assert list(cached.keys()) == ["0001"]

    # Different adapter_file must refuse to mix caches unless --no-resume is passed.
    other_meta = run_eval._gen_meta(_args(tmp_path, adapter_file="other.safetensors"))
    with pytest.raises(SystemExit):
        run_eval._load_cached_generations(out, other_meta, resume=True)

    assert run_eval._load_cached_generations(out, other_meta, resume=False) == {}
    assert not (out / "generations.jsonl").exists()


def test_chunked_resume_and_scoring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    splits_dir = tmp_path / "data" / "splits"
    refs_dir = tmp_path / "data" / "refs"
    splits_dir.mkdir(parents=True)
    refs_dir.mkdir(parents=True)

    rows = [{"row_id": f"r{i}", "prompt": f"p{i}", "answer": "", "code_sha": f"s{i}"} for i in range(5)]
    (splits_dir / "dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    # Pre-seed 1 cached prompt so only 4 remain (2 chunks of size 2).
    out = tmp_path / "runs" / "eval" / "unit_dev"
    out.mkdir(parents=True)
    meta = run_eval._gen_meta(_args(tmp_path, data_dir=Path("data")))
    run_eval._append_cached_generations(
        out,
        meta,
        [{"row_id": "r0", "attempts": [{"text": "cached", "n_tokens": 2, "mean_logprob": -0.1, "truncated": False}], "gen_seconds": 0.5}],
    )

    chunks_seen: list[list[str]] = []

    def fake_run_chunk(chunk_ids: list[str], args: argparse.Namespace) -> None:
        chunks_seen.append(chunk_ids)
        records = [
            {
                "row_id": rid,
                "attempts": [{"text": f"gen-{rid}", "n_tokens": 5, "mean_logprob": -0.2, "truncated": False}],
                "gen_seconds": 1.0,
            }
            for rid in chunk_ids
        ]
        run_eval._append_cached_generations(out, run_eval._gen_meta(args), records)

    class FakeVerifier:
        def __init__(self, refs: Path) -> None:
            self.refs = refs

        def score_many(self, pairs: list[tuple[str, str]], workers: int = 1) -> list[Score]:
            assert [rid for _, rid in pairs] == [f"r{i}" for i in range(5)]
            assert pairs[0][0] == "cached"
            return [Score(status="ok", valid=True, iou=1.0, d=0.0, cd_cadcoder=0.0, reward=1.0) for _ in pairs]

    monkeypatch.setattr(run_eval, "_run_chunk_subprocess", fake_run_chunk)
    monkeypatch.setattr(run_eval, "Verifier", FakeVerifier)
    monkeypatch.setattr(
        run_eval.sys,
        "argv",
        ["run_eval", "--name", "unit", "--split", "dev", "--data-dir", "data", "--model", "fake-model", "--batch", "2", "--chunk-size", "2", "--workers", "1", "--max-tokens", "256"],
    )

    run_eval.main()

    assert chunks_seen == [["r1", "r2"], ["r3", "r4"]]
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["n_prompts"] == 5
    assert metrics["pass@1"] == 1.0
    assert metrics["verifier_calls"] == 5
    assert pytest.approx(metrics["gen_minutes"], rel=1e-4) == 4.5 / 60
    samples = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
    assert [s["row_id"] for s in samples] == [f"r{i}" for i in range(5)]
    assert samples[0]["text"] == "cached"
    assert samples[4]["text"] == "gen-r4"


def test_stage_adapter_cleans_up(tmp_path: Path) -> None:
    src = tmp_path / "adapter"
    src.mkdir()
    (src / "adapter_config.json").write_text("{}")
    (src / "ckpt.safetensors").write_text("weights")

    staged_dir: Path | None = None
    with run_eval._stage_adapter(src, "ckpt.safetensors") as staged:
        assert staged is not None
        staged_dir = staged
        assert (staged / "adapter_config.json").exists()
        assert (staged / "adapters.safetensors").read_text() == "weights"
    assert staged_dir is not None and not staged_dir.exists()
