"""Independent event-specificity review on final D2 images. Never send method, stance or copy."""

import argparse
import json
from collections import Counter
from pathlib import Path

from agents.candidates import event_specificity
from backends.llm_vlm import Chat
from config import ROOT, Config
from schemas.dataset_io import EvalSample, read_rows, safe_path, unique
from scripts.run_batch import common_args, experiment, modes
from scripts.validate_outputs import validate


def assess(data, exp, mode, cfg, live=False):
    if live == cfg.mock_llm:
        raise ValueError(
            "Use mock_llm=true for local checks, or --live with mock_llm=false for VLM review"
        )
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    predictions = validate(data, exp, mode)
    results = []
    chat = Chat(cfg)
    try:
        for sid, row in predictions.items():
            output = row.output
            sample = samples[sid]
            rating = None
            if not output.image_path:
                status = "missing"
            elif output.image_source == "generated" and row.runtime_meta.t2i_model.startswith("mock-"):
                status = "placeholder"
            elif not live:
                status = "offline"
            else:
                image = safe_path(exp.parent.parent, output.image_path)
                rating = event_specificity(chat, sample.background, sample.proposition, image)
                status = "rated"
            results.append(
                dict(sample_id=sid, status=status, rating=rating.model_dump() if rating else None)
            )
    finally:
        chat.close()
    levels = [r["rating"]["level"] for r in results if r["rating"]]
    report = dict(
        method=mode,
        reviewer=cfg.vlm_critic_model if live else None,
        counts=dict(Counter(r["status"] for r in results)),
        distribution=dict(Counter(levels)),
        mean=sum(levels) / len(levels) if levels else None,
        items=results,
    )
    suffix = "live" if live else "offline"
    (exp / f"specificity_{mode}_{suffix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common_args(parser)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument(
        "--live", action="store_true", help="Send real images to configured VLM for review"
    )
    args = parser.parse_args()
    for mode in modes(args.mode):
        report = assess(args.data, experiment(args.exp_name), mode, Config.load(args.config), args.live)
        print(mode, report["counts"], "mean:", report["mean"])
