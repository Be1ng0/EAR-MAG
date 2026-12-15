"""Prepare a controlled, offline EAIG4SD-inspired experiment. No image/model calls."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import yaml

from agents.ranking import Candidate, rerank
from agents.visual_evidence import visual_evidence
from config import ROOT, Config
from retriever.internal_kb import StrictIsolatedRetriever
from schemas.dataset_io import EvalSample, Identity, Nonempty, Strict, read_rows, unique
from schemas.prediction_io import PredictionOutput


class Ratings(Strict):
    sample_id: Nonempty
    arm: Literal["eaig_adapted", "eaig_visual_evidence"]
    candidates: list[Candidate]


def variants(s, text, budget):
    # The main paired comparison holds the wording, background and target fixed.
    # A separate affect estimate is needed only for the nine-slot design.
    g, t, stance = s.proposition, text, s.stance
    raw = [
        dict(text=t),
        dict(text=t, target=g),
        dict(text=t, target=g, stance=stance),
        dict(text=t, target=g, stance=stance, sentiment_from_text_required=True),
        dict(target=g, stance=stance),
    ]
    slots = [dict(slot=i, enhance=False, content=v) for i, v in enumerate(raw, 1)]
    slots += [dict(slot=i + 5, enhance=True, content=v) for i, v in enumerate(raw[:4], 1)]
    return [v for v in slots if budget == 9 or v["slot"] in (2, 3, 8)]


def prepare(data, predictions, queries, budget):
    cfg = Config.load(enable_video=False, enable_web_search=False)
    cfg.embedding_model = None
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    drafts = unique(read_rows(predictions, PredictionOutput))
    if not samples or samples.keys() != drafts.keys():
        raise ValueError("Mismatched sample IDs")
    kb = StrictIsolatedRetriever(data / "internal_media_kb", cfg)
    for sid, s in samples.items():
        row = drafts[sid]
        if (
            row.method != "zero_shot"
            or row.trace.retrieved_text_ids
            or row.trace.retrieved_media_ids
            or any(getattr(s, k) != getattr(row, k) for k in Identity.model_fields)
        ):
            raise ValueError("Fixed text must come from matching zero_shot predictions")
        base = dict(
            sample_id=sid,
            language=s.language,
            background=s.background.model_dump(),
            text_origin=row.runtime_meta.llm_model,
            stage="plan_only",
            slots=variants(s, row.output.text, budget),
            instruction="按槽位构造画面，增强槽位先转写为具体可见的场景。只允许背景中的事实。视觉参考只用于物体、动作和布局，避免复刻人脸、水印或虚构现场。",
        )
        yield base | dict(arm="eaig_adapted", visual_evidence=[])
        query = queries.get(sid, s.background.summary + " " + s.proposition)
        result = kb.retrieve(
            s, SimpleNamespace(text_evidence_query=s.proposition, visual_intent_query=query)
        )
        cues = visual_evidence(s, result.images)
        yield base | dict(arm="eaig_visual_evidence", visual_evidence=cues, visual_query=query)


def score(plans, ratings):
    rows = list(read_rows(ratings, Ratings))
    expected = {(p["sample_id"], p["arm"]): {v["slot"] for v in p["slots"]} for p in plans}
    keys = {(r.sample_id, r.arm) for r in rows}
    if len(rows) != len(keys) or keys != expected.keys():
        raise ValueError("Missing or duplicate rating groups")
    for row in rows:
        if {i.slot for i in row.candidates} != expected[row.sample_id, row.arm]:
            raise ValueError("Rating slots must match the planned budget")
        ranked = rerank(row.candidates)
        yield dict(sample_id=row.sample_id, arm=row.arm, winner=ranked[0]["slot"], ranking=ranked)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data/bus_pilot")
    ap.add_argument(
        "--predictions", type=Path, default=ROOT / "outputs/bus_pilot/predictions_zero_shot.jsonl"
    )
    ap.add_argument("--budget", type=int, choices=[3, 9], default=3)
    ap.add_argument(
        "--bus-queries", action="store_true", help="Use manually specified queries only in the bus pilot"
    )
    ap.add_argument("--ratings", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/eaig_pair")
    args = ap.parse_args()
    queries = {}
    if args.bus_queries:
        cases = yaml.safe_load((ROOT / "configs/bus_pilot.yaml").read_text())
        queries = {"E_HZ_BUS_01_V02_" + key: r["visual"] for key, r in cases.items()}
    plans = list(prepare(args.data, args.predictions, queries, args.budget))
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / f"plans_{args.budget}.jsonl"
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in plans)
    if args.ratings:
        if not path.is_file() or content != path.read_text():
            raise ValueError("Regenerate matching plans in a separate directory before scoring")
        results = list(score(plans, args.ratings))
        (args.out / f"ranking_{args.budget}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in results)
        )
        print("ranked groups", len(results))
    else:
        path.write_text(content)
        print(path, len(plans), "groups,", len(plans) * args.budget, "planned slots, no model calls")


if __name__ == "__main__":
    main()
