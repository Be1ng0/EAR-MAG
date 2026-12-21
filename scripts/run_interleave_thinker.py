"""CLI entrypoint for standalone B3 (InterleaveThinker-Adapted) baseline."""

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
from baselines.interleave_thinker_baseline import (  # noqa: E402
    DEFAULT_MAX_ITERATIONS,
    METHOD,
    InterleaveThinkerRunner,
    audit_interleave_thinker,
    manifest,
    resume,
    run_stage_critique,
    run_stage_finalize,
    run_stage_gen1,
    run_stage_plan,
    validate_max_iterations,
)
from config import ROOT, Config  # noqa: E402
from schemas.dataset_io import EvalSample, read_rows, safe_path, unique  # noqa: E402
from scripts.run_batch import experiment  # noqa: E402


def run_interleave_thinker(
    cfg: Config,
    data: Path,
    exp: Path,
    *,
    planner_ckpt: str | Path | None = None,
    critic_ckpt: str | Path | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    device: str = "auto",
    offload: str = "auto",
    limit: int | None = None,
    backend=None,
) -> int:
    validate_max_iterations(max_iterations)
    data = Path(data)
    exp = Path(exp)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    if not samples:
        raise ValueError("Empty dataset")
    manifest(
        exp,
        data,
        cfg,
        planner_ckpt=str(planner_ckpt) if planner_ckpt else None,
        critic_ckpt=str(critic_ckpt) if critic_ckpt else None,
        max_iterations=max_iterations,
    )
    path = exp / f"predictions_{METHOD}.jsonl"
    done = resume(path)
    for sid, row in done.items():
        if sid not in samples or row.method != METHOD:
            raise ValueError(f"Unexpected completed row: {sid}")
        if row.output.image_path and not safe_path(exp.parent.parent, row.output.image_path).is_file():
            raise ValueError(f"Missing saved media for {sid}: {row.output.image_path}")
        if not (exp / METHOD / "generation" / f"{sid}.json").is_file():
            raise ValueError(f"Missing generation log for {sid}")

    pending = [s for s in list(samples.values())[:limit] if s.sample_id not in done]
    print(METHOD, "completed:", len(done), "pending:", len(pending))
    if not pending:
        return 0

    runner = InterleaveThinkerRunner(
        cfg,
        data,
        exp,
        planner_ckpt=planner_ckpt,
        critic_ckpt=critic_ckpt,
        max_iterations=max_iterations,
        device=device,
        offload=offload,  # type: ignore[arg-type]
        backend=backend,
    )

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
    # Local GPU models serialize inference anyway, while keeping ThreadPoolExecutor compatible with cfg.workers.
    workers = 1 if (not cfg.mock_llm and backend is None) else cfg.workers
    with path.open("a", encoding="utf8") as stream, ThreadPoolExecutor(workers) as pool:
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
    ap.add_argument("--exp_name", default="interleave_thinker_demo")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    ap.add_argument("--planner_ckpt", type=str, default=None, help="Local InterleaveThinker-Planner-8B directory")
    ap.add_argument("--critic_ckpt", type=str, default=None, help="Local InterleaveThinker-Critic-8B directory")
    ap.add_argument("--max_iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    ap.add_argument("--device", default="auto", help="cuda:0, cpu, or auto")
    ap.add_argument("--offload", choices=("auto", "always", "never"), default="auto")
    ap.add_argument(
        "--stage",
        choices=("all", "plan", "gen1", "critique", "finalize"),
        default="all",
        help="Run full loop or one HPC split stage (plan/critique on GPU; gen1/finalize on login node)",
    )
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--mock_llm", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--mock_media", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--audit", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    overrides = {
        k: v for k, v in vars(args).items() if k in Config.model_fields and v is not None
    }
    cfg = Config.load(args.config, **overrides)
    exp = experiment(args.exp_name)
    if args.stage == "all":
        failures = run_interleave_thinker(
            cfg,
            args.data,
            exp,
            planner_ckpt=args.planner_ckpt,
            critic_ckpt=args.critic_ckpt,
            max_iterations=args.max_iterations,
            device=args.device,
            offload=args.offload,
            limit=args.limit,
        )
    elif args.stage == "plan":
        failures = run_stage_plan(
            cfg,
            args.data,
            exp,
            planner_ckpt=args.planner_ckpt,
            critic_ckpt=args.critic_ckpt,
            max_iterations=args.max_iterations,
            device=args.device,
            limit=args.limit,
        )
    elif args.stage == "gen1":
        failures = run_stage_gen1(cfg, args.data, exp, limit=args.limit)
    elif args.stage == "critique":
        failures = run_stage_critique(
            cfg,
            args.data,
            exp,
            critic_ckpt=args.critic_ckpt,
            device=args.device,
            limit=args.limit,
        )
    else:
        failures = run_stage_finalize(
            cfg,
            args.data,
            exp,
            planner_ckpt=args.planner_ckpt,
            critic_ckpt=args.critic_ckpt,
            max_iterations=args.max_iterations,
            limit=args.limit,
        )
    if args.audit and args.stage in ("all", "finalize"):
        rows = audit_interleave_thinker(args.data, exp, allow_incomplete=args.limit is not None)
        print(f"audit ok: {METHOD} ({len(rows)} rows)")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
