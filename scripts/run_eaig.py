"""Run a matched pair with shared copy, prompt variants and image budget."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

from agents.candidates import select
from agents.visual_evidence import cue_prompt
from backends.clip_local import load_clip
from backends.llm_vlm import Chat
from backends.t2i_engine import T2IEngine
from config import ROOT, Config
from schemas.dataset_io import EvalSample, Nonempty, Strict, read_rows, unique
from scripts.eaig_pair import prepare
from scripts.run_batch import experiment


class Affect(Strict):
    sentiment: Literal["positive", "negative", "neutral", "mixed"]


class Enhanced(Strict):
    prompt: Nonempty


def base_prompts(chat, plan, text):
    """Prepare enhancements once per pair, before adding any retrieved information."""
    affect = None
    prompts = {}
    for variant in plan["slots"]:
        content = variant["content"].copy()
        if content.pop("sentiment_from_text_required", False):
            if affect is None:
                affect = (
                    "neutral"
                    if chat.cfg.mock_llm
                    else chat.ask(
                        "判断下文情感，返回 JSON，sentiment 为 positive、negative、neutral 或 mixed。\n"
                        + text,
                        Affect,
                    ).sentiment
                )
            content["sentiment"] = affect
        prompt = json.dumps(content, ensure_ascii=False)
        if variant["enhance"]:
            if chat.cfg.mock_llm:
                prompt = "Mock enhancement: " + prompt
            else:
                prompt = chat.ask(
                    "将材料转为一条具体英文绘图提示，描述主体、动作、布局。"
                    '不使用抽象立场词，不加文字，不增加事件事实。输出 JSON {"prompt":"..."}。\n'
                    + prompt,
                    Enhanced,
                ).prompt
        prompts[variant["slot"]] = prompt
    return prompts


def run_pair(cfg, data, predictions, out, budget, live=False):
    if live:
        from pipeline.orchestrator import check_batch

        check_batch(data, cfg, "full_adaptive")
        if cfg.mock_llm or cfg.mock_media:
            raise ValueError("Both real backends must be configured for --live")
    elif not (cfg.mock_llm and cfg.mock_media):
        raise ValueError("Offline run requires both mock switches. No service was called.")
    plans = list(prepare(data, predictions, {}, budget))
    if live and any(p["text_origin"].startswith("mock-") for p in plans):
        raise ValueError("A real comparison requires non-mock zero_shot text")
    if live:
        load_clip(cfg.clip_dir)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    manifest = json.dumps(
        dict(plans=plans, config=cfg.model_dump(), budget=budget), sort_keys=True, ensure_ascii=False
    )
    digest = hashlib.sha256(manifest.encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    meta = out / "paired_manifest.json"
    if meta.exists() and json.loads(meta.read_text())["digest"] != digest:
        raise ValueError("Configuration or input changed. Choose a new experiment.")
    meta.write_text(
        json.dumps(dict(digest=digest, config=cfg.model_dump(), budget=budget, live=live), indent=2)
    )
    engine = T2IEngine(cfg)
    rows = []
    for a, b in zip(plans[::2], plans[1::2], strict=True):
        sid = a["sample_id"]
        sample = samples[sid]
        text = a["slots"][0]["content"]["text"]
        directory = out / sid
        directory.mkdir(exist_ok=True)
        chat = Chat(cfg)
        try:
            cache = directory / "shared.json"
            if not cache.exists():
                base = base_prompts(chat, a, text)
                cache.write_text(json.dumps(base, ensure_ascii=False))
            shared = json.loads(cache.read_text())
            for plan in (a, b):
                arm = plan["arm"]
                folder = directory / arm
                folder.mkdir(exist_ok=True)
                result = folder / "result.json"
                if result.exists():
                    previous = json.loads(result.read_text())
                    if all((folder / f"{slot}.png").is_file() for slot in shared):
                        rows.append(previous)
                        continue
                prompts = {}
                images = {}
                for raw, prompt in shared.items():
                    slot = int(raw)
                    guide = plan["instruction"] + "\n" + sample.background.model_dump_json()
                    prompts[slot] = prompt + cue_prompt(plan["visual_evidence"]) + "\n" + guide
                    path = folder / f"{slot}.png"
                    # Never reuse a partially written image.
                    if not path.exists():
                        engine.generate(
                            prompts[slot], folder / "pending.png", seed=cfg.seed + slot
                        ).replace(path)
                    images[slot] = path
                winner, report = select(chat, sample, text, images)
                record = dict(
                    sample_id=sid,
                    arm=arm,
                    mock=not live,
                    seed_by_slot={slot: cfg.seed + slot for slot in images}
                    if live and cfg.t2i_backend == "diffusers"
                    else None,
                    text=text,
                    winner=winner,
                    file=images[winner].relative_to(out).as_posix(),
                    reference_ids=[r["media_id"] for r in plan["visual_evidence"]],
                    prompts=prompts,
                    **report,
                )
                tmp = folder / "pending.json"
                tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
                tmp.replace(result)
                rows.append(record)
        finally:
            chat.close()
    (out / "paired_results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/bus_pilot")
    ap.add_argument(
        "--predictions", type=Path, default=ROOT / "outputs/bus_pilot/predictions_zero_shot.jsonl"
    )
    ap.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    ap.add_argument("--budget", type=int, choices=[3, 9], default=3)
    ap.add_argument("--exp_name", default="pair_demo")
    ap.add_argument(
        "--live", action="store_true", help="Use configured model services. Charges may apply."
    )
    args = ap.parse_args()
    out = experiment(args.exp_name)
    rows = run_pair(Config.load(args.config), args.data, args.predictions, out, args.budget, args.live)
    print(
        "live" if args.live else "mock, no semantic scores",
        len(rows),
        "groups",
        out / "paired_results.jsonl",
    )


if __name__ == "__main__":
    main()
