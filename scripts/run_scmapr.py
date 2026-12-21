"""CLI entrypoint for standalone SCMAPR-Adapted video generation baseline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backends.llm_vlm import ModelJSONError  # noqa: E402
from baselines.scmapr_baseline import (  # noqa: E402
    DEFAULT_MAX_REVISIONS,
    METHOD,
    ScmaprBaselineRunner,
    audit_scmapr_adapted,
    ensure_video_config,
    manifest,
    resume,
    validate_max_revisions,
)
from config import ROOT, Config  # noqa: E402
from schemas.dataset_io import EvalSample, read_rows, safe_path, unique  # noqa: E402
from scripts.run_batch import experiment  # noqa: E402


def run_scmapr_adapted(
    cfg: Config,
    data: Path,
    exp: Path,
    *,
    limit: int | None = None,
    max_revisions: int = DEFAULT_MAX_REVISIONS,
) -> int:
    validate_max_revisions(max_revisions)
    cfg = ensure_video_config(cfg)
    data = Path(data)
    exp = Path(exp)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    if not samples:
        raise ValueError("Empty dataset")
    manifest(exp, data, cfg, max_revisions=max_revisions)
    path = exp / f"predictions_{METHOD}.jsonl"
    done = resume(path)
    for sid, row in done.items():
        if sid not in samples or row.method != METHOD:
            raise ValueError(f"Unexpected completed row: {sid}")
        for rel in (row.output.image_path, row.output.video_path):
            if not rel or not safe_path(exp.parent.parent, rel).is_file():
                raise ValueError(f"Missing saved media for {sid}: {rel}")
        if not (exp / METHOD / "generation" / f"{sid}.json").is_file():
            raise ValueError(f"Missing generation log for {sid}")

    pending = [s for s in list(samples.values())[:limit] if s.sample_id not in done]
    print(METHOD, "completed:", len(done), "pending:", len(pending))
    if not pending:
        return 0

    runner = ScmaprBaselineRunner(cfg, data, exp, max_revisions=max_revisions)

    def attempt(sample: EvalSample):
        for i in range(cfg.sample_retries + 1):
            try:
                return runner.run_sample(sample)
            except ModelJSONError:
                raise
            except Exception:
                if i == cfg.sample_retries:
                    raise
                time.sleep(2**i)

    failures = 0
    with path.open("a", encoding="utf8") as stream, ThreadPoolExecutor(cfg.workers) as pool:
        futures = {pool.submit(attempt, s): s for s in pending}
        for future in tqdm(as_completed(futures), total=len(pending), desc=METHOD):
            try:
                result = future.result()
            except Exception as exc:
                failures += 1
                error = {"sample_id": futures[future].sample_id, "error": type(exc).__name__}
                if isinstance(exc, (KeyError, ModelJSONError, FileNotFoundError, ValueError)):
                    error["reason"] = str(exc)[:250]
                print(error)
                with (exp / f"errors_{METHOD}.jsonl").open("a", encoding="utf8") as errors:
                    errors.write(json.dumps(error, ensure_ascii=False) + "\n")
                continue
            stream.write(result.model_dump_json() + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return failures


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/mock")
    ap.add_argument("--exp_name", default="scmapr_demo")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    ap.add_argument("--max_revisions", type=int, default=DEFAULT_MAX_REVISIONS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--video_duration", type=int)
    ap.add_argument("--video_resolution", choices=("540p", "720p", "1080p"))
    ap.add_argument("--video_aspect_ratio", choices=("16:9", "9:16", "1:1"))
    ap.add_argument("--t2v_model")
    ap.add_argument("--mock_llm", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--mock_media", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--audit", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        validate_max_revisions(args.max_revisions)
    except ValueError as exc:
        ap.error(str(exc))
    overrides = {
        k: v for k, v in vars(args).items() if k in Config.model_fields and v is not None
    }
    overrides["target_modality"] = "video"
    overrides["enable_video"] = True
    cfg = Config.load(args.config, **overrides)
    exp = experiment(args.exp_name)
    failures = run_scmapr_adapted(
        cfg,
        args.data,
        exp,
        limit=args.limit,
        max_revisions=args.max_revisions,
    )
    if failures:
        raise SystemExit(f"{failures} failures, see {exp}/errors_{METHOD}.jsonl")
    if args.audit:
        rows = audit_scmapr_adapted(args.data, exp, allow_incomplete=args.limit is not None)
        print(METHOD, "audit ok:", len(rows))


if __name__ == "__main__":
    main()
