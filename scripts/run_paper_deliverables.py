"""Run, audit and package the paper's methods for Part 4 evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baselines.eaig_baseline import (  # noqa: E402
    DEFAULT_BUDGET as EAIG_DEFAULT_BUDGET,
)
from baselines.eaig_baseline import (  # noqa: E402
    METHOD as EAIG_ADAPTED,
)
from baselines.eaig_baseline import (  # noqa: E402
    EaigPredictionOutput,
    audit_eaig_adapted,
    validate_budget,
)
from baselines.llm_i_adapter import METHOD as LLM_I  # noqa: E402
from baselines.llm_i_adapter import LlmIPredictionOutput, audit_llm_i, load_system_prompt  # noqa: E402
from baselines.llm_i_adapter import check_batch as check_llm_i_batch  # noqa: E402
from baselines.scmapr_baseline import (  # noqa: E402
    DEFAULT_MAX_REVISIONS as SCMAPR_DEFAULT_MAX_REVISIONS,
)
from baselines.scmapr_baseline import METHOD as SCMAPR_ADAPTED  # noqa: E402
from baselines.scmapr_baseline import ScmaprPredictionOutput, audit_scmapr_adapted  # noqa: E402
from config import ROOT, Config  # noqa: E402
from pipeline.image_video import load_image_rows, video_manifest  # noqa: E402
from schemas.dataset_io import EvalSample, KBMediaItem, KBTextItem, read_rows, unique  # noqa: E402
from schemas.prediction_io import MODES, PredictionOutput  # noqa: E402
from scripts import (  # noqa: E402
    export_eval,
    run_baselines,
    run_batch,
    run_eaig_baseline,
    run_llm_i,
    run_scmapr,
    validate_outputs,
)

SUITES = {
    "main4": MODES,
    "baselines": (*run_baselines.BASELINES, LLM_I),
    "all8": (*MODES, *run_baselines.BASELINES, LLM_I),
    "all9": (*MODES, EAIG_ADAPTED, *run_baselines.BASELINES, LLM_I),
    "video_all": (*MODES, "caption_rag", "rule_based_hybrid", SCMAPR_ADAPTED),
}
ALL_SUPPORTED = (*MODES, EAIG_ADAPTED, *run_baselines.BASELINES, LLM_I, SCMAPR_ADAPTED)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/paper_20261215_kb")
    parser.add_argument("--exp_name", default="paper_deliverable")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--suite", choices=SUITES, default="all8")
    parser.add_argument("--methods", help="Comma-separated method names, overriding --suite")
    parser.add_argument("--modality", dest="target_modality", choices=("image", "video"))
    parser.add_argument("--video_image_exp", help="同方法、同题的图文实验名")
    parser.add_argument("--video_duration", type=int)
    parser.add_argument("--video_resolution", choices=("540p", "720p", "1080p"))
    parser.add_argument("--video_aspect_ratio", choices=("16:9", "9:16", "1:1"))
    parser.add_argument("--t2v_model")
    parser.add_argument("--scmapr_max_revisions", type=int, default=SCMAPR_DEFAULT_MAX_REVISIONS)
    parser.add_argument("--limit", type=int, help="Run or audit the first N tasks")
    parser.add_argument("--workers", type=int)
    for setting in ("enable_video", "mock_llm", "mock_media"):
        parser.add_argument(f"--{setting}", action=argparse.BooleanOptionalAction)
    parser.add_argument("--generation_candidates", choices=(1, 3, 9), type=int)
    parser.add_argument("--clip_dir")
    parser.add_argument("--eaig_budget", choices=(3, 9), type=int, default=EAIG_DEFAULT_BUDGET)
    parser.add_argument("--hybrid_threshold", type=float, default=run_baselines.DEFAULT_HYBRID_THRESHOLD)
    parser.add_argument("--require-clip", action="store_true")
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--max-tool-rounds", type=int, default=4)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--dry-run", action="store_true", help="Check inputs and print the plan")
    operation.add_argument("--audit-only", action="store_true", help="Audit existing predictions")
    parser.add_argument("--export-d2", action="store_true", help="Export audited, full-dataset results")
    return parser


def selected_methods(args):
    if args.methods is None:
        return SUITES[args.suite]
    methods = tuple(dict.fromkeys(name.strip() for name in args.methods.split(",")))
    invalid = [name for name in methods if name not in ALL_SUPPORTED]
    if invalid:
        raise ValueError(f"Invalid --methods entries: {', '.join(repr(name) for name in invalid)}")
    return methods


def preflight(args, cfg, methods):
    data = args.data
    if args.suite == "video_all" and cfg.target_modality != "video":
        raise ValueError("video_all requires --modality video")
    if cfg.target_modality == "video":
        if not set(methods) <= set(SUITES["video_all"]):
            raise ValueError("请选择 --suite video_all 或其中的视频方法")
        for method in methods:
            video_manifest(cfg, run_batch.experiment(args.exp_name), method)
    for method in methods:
        if method in (EAIG_ADAPTED, SCMAPR_ADAPTED):
            continue
        check = check_llm_i_batch if method == LLM_I else run_batch.check_batch
        check(data, cfg, method)
        if cfg.target_modality == "video" and cfg.video_image_exp:
            load_image_rows(cfg, data, run_batch.experiment(args.exp_name), method)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    if not samples:
        raise ValueError(f"Empty evaluation dataset: {data}")
    for sample in samples.values():
        # EvalSample derives language lazily from the task text.
        _ = sample.language
    kb = data / "internal_media_kb"
    if any(method not in ("zero_shot", LLM_I, EAIG_ADAPTED, SCMAPR_ADAPTED) for method in methods):
        unique(read_rows(kb / "kb_text.jsonl", KBTextItem), "record_id")
    if any(method not in ("zero_shot", EAIG_ADAPTED, SCMAPR_ADAPTED) for method in methods):
        unique(read_rows(kb / "kb_media.jsonl", KBMediaItem), "media_id")
    if SCMAPR_ADAPTED in methods and args.scmapr_max_revisions < 0:
        raise ValueError("--scmapr_max_revisions must be non-negative")
    if EAIG_ADAPTED in methods:
        validate_budget(args.eaig_budget)
        if not (cfg.mock_llm or cfg.mock_media):
            from backends.clip_local import resolve_clip_dir

            resolve_clip_dir(cfg.clip_dir)
    if args.require_clip and not (cfg.target_modality == "video" and cfg.video_image_exp) and any(
        method in methods for method in ("newsimages_adapted", "rule_based_hybrid")
    ):
        from backends.clip_local import resolve_clip_dir

        resolve_clip_dir(cfg.clip_dir)
    if "rule_based_hybrid" in methods:
        run_baselines.validate_hybrid_threshold(args.hybrid_threshold)
    if LLM_I in methods:
        if args.max_tool_rounds < 1:
            raise ValueError("--max-tool-rounds must be positive")
        load_system_prompt(args.system_prompt_file)
    return samples


def backend(mock_llm: bool, mock_media: bool) -> str:
    return "simulation" if mock_llm or mock_media else "live"


def read_experiment_backend(exp: Path, method: str) -> str:
    manifest = json.loads((exp / f"manifest_{method}.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    return backend(cfg["mock_llm"], cfg["mock_media"])


def audit_config_path(path, args):
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return str(args.config)
    if isinstance(previous, dict) and previous.get("data_dir") == str(args.data):
        saved = previous.get("config_path")
        if isinstance(saved, str) and saved:
            return saved
    return str(args.config)


def run_method(args, cfg, exp, method):
    if method in MODES:
        return run_batch.run(cfg, args.data, exp, method, limit=args.limit)
    if method == EAIG_ADAPTED:
        return run_eaig_baseline.run_eaig_adapted(
            cfg, args.data, exp, limit=args.limit, budget=args.eaig_budget
        )
    if method == SCMAPR_ADAPTED:
        return run_scmapr.run_scmapr_adapted(
            cfg, args.data, exp, limit=args.limit, max_revisions=args.scmapr_max_revisions
        )
    if method == LLM_I:
        return run_llm_i.run_llm_i(
            cfg,
            args.data,
            exp,
            limit=args.limit,
            system_prompt_file=args.system_prompt_file,
            max_tool_rounds=args.max_tool_rounds,
        )
    options = {}
    if method in ("newsimages_adapted", "rule_based_hybrid"):
        options["require_clip"] = args.require_clip
    if method == "rule_based_hybrid":
        options["hybrid_threshold"] = args.hybrid_threshold
    return run_baselines.run_baseline(cfg, args.data, exp, method, limit=args.limit, **options)


def audit_method(data, exp, method, *, allow_incomplete):
    if method in MODES:
        return validate_outputs.validate(data, exp, method, allow_incomplete=allow_incomplete)
    if method == EAIG_ADAPTED:
        return audit_eaig_adapted(data, exp, allow_incomplete=allow_incomplete)
    if method == SCMAPR_ADAPTED:
        return audit_scmapr_adapted(data, exp, allow_incomplete=allow_incomplete)
    if method == LLM_I:
        return audit_llm_i(data, exp, allow_incomplete=allow_incomplete)
    return run_baselines.audit_baseline(data, exp, method, allow_incomplete=allow_incomplete)


def summarize_saved_predictions(path, method):
    """Report readable rows even when completeness or isolation checks fail."""
    if method in MODES:
        schema = PredictionOutput
    elif method == EAIG_ADAPTED:
        schema = EaigPredictionOutput
    elif method == SCMAPR_ADAPTED:
        schema = ScmaprPredictionOutput
    elif method == LLM_I:
        schema = LlmIPredictionOutput
    else:
        schema = run_baselines.BaselinePredictionOutput
    return summarize(unique(read_rows(path, schema)))


def summarize(rows):
    images = dict.fromkeys(("retrieved", "generated", "none"), 0)
    videos = dict.fromkeys(("retrieved", "i2v_generated", "t2v_generated", "none"), 0)
    fallbacks = tokens = 0
    latency = 0.0
    for row in rows.values():
        images[row.output.image_source] += 1
        videos[row.output.video_source] += 1
        fallbacks += row.routing_telemetry.fallback_triggered
        tokens += row.runtime_meta.total_tokens
        latency += row.runtime_meta.latency_sec
    return {
        "completed": len(rows),
        "image_sources": images,
        "video_sources": videos,
        "fallback_count": fallbacks,
        "avg_latency_sec": latency / len(rows) if rows else None,
        "total_tokens": tokens,
    }


def deliver_method(args, cfg, exp, method, expected_ids, mode, export_d2):
    predictions = exp / f"predictions_{method}.jsonl"
    entry = {
        "status": "failed",
        "audit_passed": False,
        "predictions_file": str(predictions),
        "d2_export_file": None,
        **summarize({}),
    }
    problems = []
    if not args.audit_only:
        try:
            failures = run_method(args, cfg, exp, method)
            if failures:
                problems.append(f"Generation failed for {failures} task(s); see errors_{method}.jsonl")
        except Exception as exc:
            problems.append(f"Generation failed: {exc}")
    try:
        saved_mode = read_experiment_backend(exp, method)
        if saved_mode != mode:
            raise ValueError(f"Saved backend {saved_mode} differs from the experiment backend {mode}")
        rows = audit_method(args.data, exp, method, allow_incomplete=args.limit is not None)
        entry.update(summarize(rows))
        missing = expected_ids - rows.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} requested task(s): {', '.join(sorted(missing))}")
        entry["audit_passed"] = True
    except Exception as exc:
        problems.append(f"Audit failed: {exc}")
        try:
            entry.update(summarize_saved_predictions(predictions, method))
        except (ValueError, OSError):
            pass

    if export_d2 and not problems:
        try:
            export_eval.export(args.data, exp, method)
            exported = exp / f"evaluation_{mode}_{method}.jsonl"
            if not exported.is_file():
                raise FileNotFoundError(exported)
            entry["d2_export_file"] = str(exported)
        except Exception as exc:
            problems.append(f"D2 export failed: {exc}")
    if problems:
        entry["errors"] = problems
    else:
        entry["status"] = "ok"
    return entry


def print_summary(entries, modality="image"):
    if modality == "video":
        print(
            f"\n{'Method':<22} {'Status':<8} {'Done':>6} {'Audit':<5} "
            f"{'Ret.':>5} {'I2V':>5} {'T2V':>5} {'None':>5}  D2"
        )
        for method, entry in entries.items():
            audit = "pass" if entry["audit_passed"] else "fail"
            videos = entry["video_sources"]
            exported = "yes" if entry["d2_export_file"] else "-"
            print(
                f"{method:<22} {entry['status']:<8} {entry['completed']:>6} {audit:<5} "
                f"{videos['retrieved']:>5} {videos['i2v_generated']:>5} "
                f"{videos['t2v_generated']:>5} {videos['none']:>5}  {exported}"
            )
            for error in entry.get("errors", ()):
                print(f"  {error}")
        return
    print(
        f"\n{'Method':<22} {'Status':<8} {'Done':>6} {'Audit':<5} {'Ret.':>5} {'Gen.':>5} {'None':>5}  D2"
    )
    for method, entry in entries.items():
        audit = "pass" if entry["audit_passed"] else "fail"
        images = entry["image_sources"]
        exported = "yes" if entry["d2_export_file"] else "-"
        print(
            f"{method:<22} {entry['status']:<8} {entry['completed']:>6} {audit:<5} "
            f"{images['retrieved']:>5} {images['generated']:>5} {images['none']:>5}  {exported}"
        )
        for error in entry.get("errors", ()):
            print(f"  {error}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.limit is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        methods = selected_methods(args)
        exp = run_batch.experiment(args.exp_name).resolve()
        args.data = args.data.resolve()
        args.config = args.config.resolve()
        overrides = {
            name: value for name, value in vars(args).items() if name in Config.model_fields
        }
        if args.suite == "video_all" and overrides.get("target_modality") is None:
            overrides["target_modality"] = "video"
        if overrides.get("target_modality") == "video" and overrides.get("enable_video") is None:
            overrides["enable_video"] = True
        cfg = Config.load(args.config, **overrides)
        if args.audit_only:
            samples = unique(read_rows(args.data / "eval_dataset.jsonl", EvalSample))
            if not samples:
                raise ValueError(f"Empty evaluation dataset: {args.data}")
        else:
            samples = preflight(args, cfg, methods)
    except Exception as exc:
        parser.error(str(exc))

    mode = backend(cfg.mock_llm, cfg.mock_media)
    if args.audit_only:
        # Existing runs carry their effective flags, including any CLI overrides.
        for method in methods:
            try:
                mode = read_experiment_backend(exp, method)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            break

    expected_ids = set(list(samples)[: args.limit])
    scoring_index = args.data.with_name(f"{args.data.name}_scoring") / "task_index.json"
    export_d2 = args.export_d2
    if export_d2 and args.limit is not None:
        print("Skipping D2 export because --limit was set.")
        export_d2 = False
    elif export_d2 and not scoring_index.is_file():
        print(f"Skipping D2 export because the scoring index is missing: {scoring_index}")
        export_d2 = False

    if args.dry_run:
        print(f"Dry run | {mode} | {len(expected_ids)}/{len(samples)} tasks per method | {exp}")
        for method in methods:
            print(f"  {method}: {len(expected_ids)} tasks" + (" + D2 export" if export_d2 else ""))
        return 0

    path = exp / "deliverable_manifest.json"
    entries = {
        method: deliver_method(args, cfg, exp, method, expected_ids, mode, export_d2)
        for method in methods
    }
    manifest = {
        "exp_name": args.exp_name,
        "data_dir": str(args.data),
        "config_path": audit_config_path(path, args) if args.audit_only else str(args.config),
        "backend": mode,
        "modality": cfg.target_modality,
        "total_tasks": len(samples),
        "limit": args.limit,
        "methods": entries,
    }
    run_baselines.save_text(path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print_summary(entries, modality=cfg.target_modality)
    print(f"Manifest: {path}")
    return int(any(entry["status"] == "failed" for entry in entries.values()))


if __name__ == "__main__":
    raise SystemExit(main())
