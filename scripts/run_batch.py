import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from backends.llm_vlm import ModelJSONError
from config import ROOT, Config
from pipeline.image_video import video_manifest
from pipeline.orchestrator import Pipeline, check_batch
from schemas.dataset_io import EvalSample, read_rows, safe_path, unique
from schemas.prediction_io import MODES, PredictionOutput


def common_args(ap):
    ap.add_argument("--data", type=Path, default=ROOT / "data/mock")
    ap.add_argument("--exp_name", default="demo")
    ap.add_argument("--mode", choices=[*MODES, "all"], default="all")


def experiment(name):
    if not re.fullmatch(r"[\w-][\w.-]{0,100}", name):
        raise ValueError("Invalid experiment name")
    return ROOT / "outputs" / name


def modes(mode):
    return MODES if mode == "all" else [mode]


def manifest(exp, data, cfg, mode):
    exp.mkdir(parents=True, exist_ok=True)
    files = [data / "eval_dataset.jsonl", *sorted((ROOT / "prompts").glob("*.txt"))]
    if (data / "batch.json").exists():
        files.append(data / "batch.json")
    if mode != "zero_shot":
        files.extend([data / "internal_media_kb" / s for s in ("kb_text.jsonl", "kb_media.jsonl")])
        if (data / "icl_examples.json").exists():
            files.append(data / "icl_examples.json")
    record = dict(
        **video_manifest(cfg, exp, mode),
        config=cfg.model_dump(exclude_unset=True, exclude={"workers", "sample_retries", "timeout"}),
        sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    path = exp / f"manifest_{mode}.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("输入、提示词或配置已变化，请使用新的 --exp_name")
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2))


def resume(path):
    if not path.exists():
        return {}
    with path.open("rb+") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                try:
                    PredictionOutput.model_validate_json(line)
                except ValueError:
                    path.with_suffix(".partial").write_bytes(line)
                    f.truncate(f.tell() - len(line))
                else:
                    f.write(b"\n")
                break
    return unique(read_rows(path, PredictionOutput))


def run(cfg, data, exp, mode, limit=None, *, sample_ids=None):
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    if not samples:
        raise ValueError("Empty dataset")
    selected = list(samples.values())
    if sample_ids is not None:
        if not sample_ids or len(set(sample_ids)) != len(sample_ids) or set(sample_ids) - samples.keys():
            raise ValueError("Expected distinct, known sample IDs")
        selected = [samples[sid] for sid in sample_ids]
    manifest(exp, data, cfg, mode)
    path = exp / f"predictions_{mode}.jsonl"
    done = resume(path)
    for sid, row in done.items():
        if sid not in samples or row.method != mode:
            raise ValueError(f"Unexpected completed row: {sid}")
        for rel in (row.output.image_path, row.output.video_path):
            if rel and not safe_path(exp.parent.parent, rel).is_file():
                raise ValueError(f"Missing saved media for {sid}: {rel}")
    pending = [s for s in selected[:limit] if s.sample_id not in done]
    print(mode, "completed:", len(done), "pending:", len(pending))
    if not pending:
        return 0
    pipeline = Pipeline(cfg, data, exp, mode)

    def attempt(s):
        for i in range(cfg.sample_retries + 1):
            try:
                return pipeline.run_sample(s)
            except ModelJSONError:
                raise
            except Exception:
                if i == cfg.sample_retries:
                    raise
                time.sleep(2**i)

    failures = 0
    with path.open("a", encoding="utf8") as stream, ThreadPoolExecutor(cfg.workers) as pool:
        futures = {pool.submit(attempt, s): s for s in pending}
        for future in tqdm(as_completed(futures), total=len(pending), desc=mode):
            try:
                result = future.result()
            except Exception as exc:
                failures += 1
                error = {"sample_id": futures[future].sample_id, "error": type(exc).__name__}
                if isinstance(exc, (KeyError, ModelJSONError, FileNotFoundError)):
                    error["reason"] = str(exc)[:250]
                print(error)
                with (exp / f"errors_{mode}.jsonl").open("a") as errors:
                    errors.write(json.dumps(error) + "\n")
                continue
            stream.write(result.model_dump_json() + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return failures


def main():
    ap = argparse.ArgumentParser()
    common_args(ap)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    ap.add_argument("--modality", dest="target_modality", choices=["image", "video"])
    ap.add_argument("--video_image_exp", help="同方法、同题的图文实验名")
    ap.add_argument("--video_duration", type=int)
    ap.add_argument("--video_resolution", choices=["540p", "720p", "1080p"])
    ap.add_argument("--video_aspect_ratio", choices=["16:9", "9:16", "1:1"])
    ap.add_argument("--t2v_model")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int)
    selection.add_argument("--sample_ids", nargs="+")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--generation_candidates", type=int, choices=[1, 3, 9])
    ap.add_argument("--clip_dir")
    ap.add_argument("--event_generate_only", action="store_true", default=None,
                    help="Diagnostic: exercise the generation branch on selected image tasks")
    ap.add_argument("--event_review", action=argparse.BooleanOptionalAction, default=None)
    for name in ("mock_media", "mock_llm", "enable_video", "enable_web_search"):
        ap.add_argument("--" + name, action=argparse.BooleanOptionalAction, default=None)
    args = ap.parse_args()
    overrides = {k: v for k, v in vars(args).items() if k in Config.model_fields}
    if overrides.get("target_modality") == "video" and overrides.get("enable_video") is None:
        overrides["enable_video"] = True
    cfg = Config.load(args.config, **overrides)
    if cfg.event_generate_only and not (
        cfg.event_review and cfg.target_modality == "image" and args.mode == "full_adaptive"
    ):
        ap.error("--event_generate_only requires --event_review --mode full_adaptive in image mode")
    exp = experiment(args.exp_name)
    check_batch(args.data, cfg, args.mode)
    failures = sum(run(cfg, args.data, exp, mode, args.limit, sample_ids=args.sample_ids) for mode in modes(args.mode))
    if failures:
        raise SystemExit(f"{failures} failures, see {exp}/errors_*.jsonl")


if __name__ == "__main__":
    main()
