"""Run the standalone B8 LLM-I-Adapted baseline."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baselines.llm_i_adapter import (  # noqa: E402
    DATASET,
    MANIFEST,
    METHOD,
    PREDICTIONS,
    LlmIAdapter,
    LlmIPredictionOutput,
    audit_llm_i,
    data_hashes,
)
from config import ROOT, Config  # noqa: E402
from schemas.dataset_io import EvalSample, read_rows, unique  # noqa: E402

ERRORS = f"errors_{METHOD}.jsonl"


def _sync(stream) -> None:
    stream.flush()
    os.fsync(stream.fileno())


def _atomic_bytes(path: Path, content: bytes) -> None:
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("wb") as stream:
            stream.write(content)
            _sync(stream)
        staged.replace(path)


def _ensure_manifest(adapter: LlmIAdapter, samples: dict) -> None:
    exp = adapter.exp
    record = {
        "method": METHOD,
        "config": adapter.cfg.model_dump(),
        "sha256": data_hashes(
            adapter.data, adapter.media.values(), {sample.event_id for sample in samples.values()}
        ),
        "system_prompt_sha256": hashlib.sha256(adapter.system_prompt.encode("utf-8")).hexdigest(),
        "max_tool_rounds": adapter.max_tool_rounds,
    }
    path = exp / MANIFEST
    if path.exists():
        saved = json.loads(path.read_bytes())
        # Runtime scheduling knobs can change on resume without changing sample inputs.
        for runtime_key in ("workers", "sample_retries", "timeout"):
            if runtime_key in saved.get("config", {}):
                record["config"][runtime_key] = saved["config"][runtime_key]
        if saved != record:
            raise ValueError("B8 manifest drift：输入、系统提示词或配置已变化，请使用新的 --exp_name")
    else:
        if (exp / PREDICTIONS).exists() or (exp / ERRORS).exists():
            raise ValueError("B8 manifest missing for existing output")
        content = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        _atomic_bytes(path, content.encode("utf-8"))


def _recover_tail(path: Path, validate) -> None:
    if not path.exists():
        return
    with path.open("rb+") as stream:
        while tail := stream.readline():
            if tail.endswith(b"\n"):
                continue
            try:
                validate(tail)
            except ValueError:
                _atomic_bytes(path.with_suffix(".partial"), tail)
                stream.truncate(stream.tell() - len(tail))
            else:
                stream.write(b"\n")
            _sync(stream)
            break


def run_llm_i(
    cfg: Config,
    data: Path,
    exp: Path,
    *,
    system_prompt_file: Path | None = None,
    max_tool_rounds: int = 4,
    limit: int | None = None,
) -> int:
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    adapter = LlmIAdapter(
        cfg, data, exp, system_prompt_file=system_prompt_file, max_tool_rounds=max_tool_rounds
    )
    data, exp = adapter.data, adapter.exp
    samples = unique(read_rows(data / DATASET, EvalSample))
    if not samples:
        raise ValueError("Empty evaluation dataset")

    exp.mkdir(parents=True, exist_ok=True)
    with (exp / f".{METHOD}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"B8 is already running in {exp}") from exc
        _ensure_manifest(adapter, samples)
        path = exp / PREDICTIONS
        error_path = exp / ERRORS
        _recover_tail(path, LlmIPredictionOutput.model_validate_json)
        _recover_tail(error_path, json.loads)
        done = audit_llm_i(data, exp, allow_incomplete=True) if path.exists() else {}
        pending = [sample for sample in list(samples.values())[:limit] if sample.sample_id not in done]
        print(METHOD, "completed:", len(done), "pending:", len(pending))
        failures = 0
        def attempt(sample: EvalSample):
            for i in range(cfg.sample_retries + 1):
                try:
                    return adapter.run_sample(sample)
                except Exception:
                    if i == cfg.sample_retries:
                        raise
                    time.sleep(2**i)

        with (
            path.open("a", encoding="utf-8") as stream,
            error_path.open("a", encoding="utf-8") as errors,
            ThreadPoolExecutor(cfg.workers) as pool,
        ):
            futures = {pool.submit(attempt, sample): sample.sample_id for sample in pending}
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as exc:
                    failures += 1
                    error = {"sample_id": futures[future], "error": type(exc).__name__}
                    if isinstance(exc, (ValueError, OSError)):
                        error["reason"] = str(exc)[:300]
                    errors.write(json.dumps(error, ensure_ascii=False) + "\n")
                    _sync(errors)
                else:
                    stream.write(row.model_dump_json() + "\n")
                    _sync(stream)
        return failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/mock")
    parser.add_argument("--exp_name", default="llm_i_demo")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--max-tool-rounds", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--mock_llm", action=argparse.BooleanOptionalAction)
    parser.add_argument("--mock_media", action=argparse.BooleanOptionalAction)
    parser.add_argument("--audit", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[\w-][\w.-]{0,100}", args.exp_name):
        parser.error("Invalid experiment name")
    cfg = Config.load(
        args.config, workers=args.workers, mock_llm=args.mock_llm, mock_media=args.mock_media
    )
    exp = ROOT / "outputs" / args.exp_name
    failures = run_llm_i(
        cfg,
        args.data,
        exp,
        system_prompt_file=args.system_prompt_file,
        max_tool_rounds=args.max_tool_rounds,
        limit=args.limit,
    )
    if failures:
        raise SystemExit(f"{failures} failures, see {exp / ERRORS}")
    if args.audit:
        rows = audit_llm_i(args.data, exp, allow_incomplete=args.limit is not None)
        print(METHOD, "audit ok:", len(rows))


if __name__ == "__main__":
    main()
