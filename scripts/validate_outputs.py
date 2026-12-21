"""Reconstruct isolation and routing from source tables, not the success flag."""

import argparse
import filecmp
import json
from collections import Counter

from PIL import Image

from agents.blind_critic import compute_composite_score, conflict, decide_action
from backends.i2v_engine import check_video
from pipeline.image_video import ROUTE, audit_pair
from retriever.isolation_filter import IsolationFilter
from schemas.dataset_io import (
    EvalSample,
    Identity,
    KBMediaItem,
    KBTextItem,
    read_rows,
    safe_path,
    unique,
)
from schemas.prediction_io import PredictionOutput
from scripts.run_batch import common_args, experiment, modes


def require(ok, message):
    if not ok:
        raise ValueError(message)


LEGACY_REASONS = {
    "FALLBACK_TO_GENERATE": {"retrieved_image_low_coordination_or_quality"},
    "REVISE_MEDIA_ONLY": {"generated_media_defect"},
    "REVISE_TEXT_ONLY": {"text_stance_fact_or_relevance_defect"},
}


def audit_history(row):
    t = row.routing_telemetry
    history = row.trace.critic_history
    reviewed = row.method in ("full_adaptive", "always_generate")
    require(reviewed == bool(history) and len(history) == t.reflection_rounds, "reflection count")
    require(t.fallback_triggered == bool(t.fallback_reason), "fallback reason")
    if not history:
        require(not t.internal_critic_passed and not t.fallback_triggered, "baseline telemetry")
        return
    require(history[0].route == t.image_initial_route, "initial route")
    fallback = None
    modality = "image" if t.video_final_route == ROUTE else t.output_modality
    for n, entry in enumerate(history, 1):
        has_alt = (
            entry.route == "RETRIEVE_DISPLAY"
            and entry.action in ("SWITCH_RETRIEVED_IMAGE", "SWITCH_RETRIEVED_VIDEO")
            and n < len(history)
        )
        verdict = decide_action(
            entry, row.stance, entry.route, has_alternative_retrieved=has_alt, modality=modality
        )
        reason_ok = entry.reason == verdict.reason or (
            entry.action == verdict.action and entry.reason in LEGACY_REASONS.get(verdict.action, set())
        )
        require(
            entry.action == verdict.action
            and entry.text_needs_fix == verdict.text_needs_fix
            and entry.media_needs_fix == verdict.media_needs_fix
            and reason_ok,
            "verdict",
        )
        require(
            not entry.error_sources or entry.error_sources == verdict.error_sources,
            "verdict error_sources",
        )
        require(
            entry.round == n and entry.score == compute_composite_score(entry, row.stance), "round/score"
        )
        if n < len(history):
            require(entry.action != "PASS", "continued after pass")
            change = entry.route == "RETRIEVE_DISPLAY" and entry.action == "FALLBACK_TO_GENERATE"
            require(history[n].route == ("PLAN_GENERATE" if change else entry.route), "route transition")
            if change:
                fallback = entry.reason
    require(fallback == t.fallback_reason, "fallback mismatch")
    best = max(history, key=lambda r: r.score)
    require(
        sum(h.selected for h in history) == 1 and best.selected and best.route == t.image_final_route,
        "best round",
    )
    require(t.internal_critic_passed == (best.action == "PASS"), "critic pass")
    if t.output_modality == "image":
        require(t.internal_critic_passed or not row.output.video_path, "unapproved video")


def audit(row, sample, mode, exp, kb, texts, media, video_enabled=None, allow_incomplete=False):
    t, o, tr = row.routing_telemetry, row.output, row.trace
    require(
        row.method == mode and all(getattr(row, k) == getattr(sample, k) for k in Identity.model_fields),
        "identity",
    )
    require(t.leakage_check_passed, "missing isolation flag")
    require(
        not any("gpt-6.1-sol" in str(v).lower() for v in row.runtime_meta.model_dump().values()),
        "judge overlap",
    )
    sources = exp / mode / "sources" / (row.sample_id + ".json")
    if sources.exists():
        texts, media = texts.copy(), media.copy()
        for raw in json.loads(sources.read_text()):
            require(raw.get("source_url"), "web provenance")
            if "media_id" in raw:
                media.setdefault(raw["media_id"], KBMediaItem.model_validate(raw))
            else:
                texts.setdefault(raw["record_id"], KBTextItem.model_validate(raw))
    candidates = [texts[i] for i in tr.retrieved_text_ids] + [media[i] for i in tr.retrieved_media_ids]
    IsolationFilter(sample.isolation_meta).audit(candidates)
    require(all(r.event_id == sample.event_id for r in candidates), "wrong event")
    require(
        len(set(tr.retrieved_text_ids)) == len(tr.retrieved_text_ids)
        and len(set(tr.retrieved_media_ids)) == len(tr.retrieved_media_ids),
        "duplicate candidate",
    )
    modality = t.output_modality
    if mode == "zero_shot":
        require(not candidates, "zero shot invoked retrieval")
    if modality == "video" and t.video_final_route != ROUTE:
        require(o.image_path is None and o.image_source == "none", "video modality emitted image")
        if mode in ("always_generate", "zero_shot"):
            require(
                t.image_initial_route == "PLAN_GENERATE"
                and o.video_source
                in (("i2v_generated", "t2v_generated", "none") if allow_incomplete else ("i2v_generated", "t2v_generated")),
                "video generation baseline",
            )
        if mode == "pure_retrieval":
            require(
                t.image_initial_route == t.image_final_route == "RETRIEVE_DISPLAY"
                and o.video_source in ("none", "retrieved"),
                "video retrieval baseline",
            )
        elif not allow_incomplete:
            require(o.video_path is not None, "missing video")
        if o.video_path or not allow_incomplete:
            generated_video = o.video_source in ("i2v_generated", "t2v_generated")
            require(
                (t.image_final_route == "PLAN_GENERATE") == generated_video,
                "video route",
            )
            require(generated_video == bool(tr.video_prompt), "video prompt")
            require(generated_video == bool(tr.video_motion_prompt), "video motion prompt")
        allowed_routes = {
            "retrieved": {"RETRIEVE_VIDEO"},
            "i2v_generated": {"REFERENCE_VIDEO", "I2V_FROM_IMAGE"},
            "t2v_generated": {"T2V_DIRECT"},
            "none": {"NONE"},
        }
        require(t.video_final_route in allowed_routes.get(o.video_source, set()), "video route")
    else:
        if mode in ("always_generate", "zero_shot"):
            require(
                t.image_initial_route == "PLAN_GENERATE"
                and o.image_source in (("generated", "none") if allow_incomplete else ("generated",))
                and o.video_source != "retrieved",
                "generation baseline",
            )
        if mode == "pure_retrieval":
            require(
                t.image_initial_route == t.image_final_route == "RETRIEVE_DISPLAY"
                and o.image_source != "generated"
                and o.video_source in ("none", "retrieved", "i2v_generated"),
                "retrieval baseline",
            )
        elif not allow_incomplete:
            require(o.image_path is not None, "missing image")
        if o.image_path or not allow_incomplete:
            require(
                (t.image_final_route == "PLAN_GENERATE") == (o.image_source == "generated"), "image route"
            )
            require((o.image_source == "generated") == bool(tr.image_prompt), "image prompt")
        require((o.video_source == "i2v_generated") == bool(tr.video_motion_prompt), "motion prompt")
        require(
            {"retrieved": "RETRIEVE_VIDEO", "i2v_generated": "I2V_FROM_IMAGE", "none": "NONE"}.get(
                o.video_source
            )
            == t.video_final_route,
            "video route",
        )
        if video_enabled is False and modality == "image":
            require(not o.video_path, "video disabled")
        if video_enabled and (mode == "zero_shot" or t.internal_critic_passed):
            require(o.video_path, "video missing")
    audit_history(row)
    for kind, mid in [("image", t.selected_kb_image_id), ("video", t.selected_kb_video_id)]:
        source = getattr(o, kind + "_source")
        rel = getattr(o, kind + "_path")
        require((source == "retrieved") == (mid is not None), "source mismatch")
        if not rel:
            continue
        file = safe_path(exp.parent.parent, rel)
        if allow_incomplete and kind == "image" and not file.is_file():
            continue
        require(
            file.is_file()
            and file.parent == (exp / mode / (kind + "s")).resolve()
            and file.stem == row.sample_id,
            f"media missing or misplaced: {rel}",
        )
        if mid is not None:
            require(mid in tr.retrieved_media_ids, "selected media outside candidates")
            item = media[mid]
            require((kind == "video") == (item.media_type == "video"), "media type")
            require(
                filecmp.cmp(file, safe_path(kb, item.media_path), shallow=False),
                "retrieval changed media",
            )
        if kind == "image":
            try:
                with Image.open(file) as image:
                    image.verify()
            except (OSError, SyntaxError):
                if not allow_incomplete:
                    raise
        else:
            duration = check_video(file)
            if source in ("i2v_generated", "t2v_generated"):
                min_dur = 4.5 if modality == "video" else 3.0
                require(min_dur <= duration <= 10.5, "generated video duration")


def summarize(rows):
    rows = list(rows)
    falls = [r for r in rows if r.routing_telemetry.fallback_triggered]
    repaired = 0
    for r in falls:
        best = next(h for h in r.trace.critic_history if h.selected)
        repaired += int(
            best.route == "PLAN_GENERATE"
            and best.relevance_ok
            and best.blind_text_stance == r.stance
            and not conflict(best, r.stance)
            and best.blind_media_stance != "irrelevant"
            and best.factual_score >= 3
        )
    retrieved = sum(r.output.image_source == "retrieved" for r in rows)
    return dict(
        n=len(rows),
        image_sources=dict(Counter(r.output.image_source for r in rows)),
        video_sources=dict(Counter(r.output.video_source for r in rows)),
        retrieval_rate=retrieved / len(rows) if rows else None,
        fallbacks=len(falls),
        repaired=repaired,
        repair_rate=repaired / len(falls) if falls else None,
        unpassed=sum(
            bool(r.trace.critic_history) and not r.routing_telemetry.internal_critic_passed for r in rows
        ),
    )


def validate(data, exp, mode, *, allow_incomplete=False):
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    require(samples, "empty evaluation set")
    kb = data / "internal_media_kb"
    texts, media = {}, {}
    if mode != "zero_shot":
        texts = unique(read_rows(kb / "kb_text.jsonl", KBTextItem), "record_id")
        media = unique(read_rows(kb / "kb_media.jsonl", KBMediaItem), "media_id")
    rows = unique(read_rows(exp / f"predictions_{mode}.jsonl", PredictionOutput))
    if allow_incomplete:
        require(rows.keys() <= samples.keys(), "Unknown sample IDs")
    else:
        require(rows.keys() == samples.keys(), f"Sample ID mismatch: {rows.keys() ^ samples.keys()}")
    manifest = exp / f"manifest_{mode}.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else {}
    enabled = saved.get("config", {}).get("enable_video")
    for key, row in rows.items():
        try:
            if saved.get("video_pipeline") or (
                row.routing_telemetry.output_modality == "video"
                and row.routing_telemetry.video_final_route == ROUTE
            ):
                audit_pair(exp, row)
            audit(row, samples[key], mode, exp, kb, texts, media, enabled, allow_incomplete)
        except Exception as exc:
            raise ValueError(f"{mode}/{key}: {exc}") from exc
    return rows


def main():
    ap = argparse.ArgumentParser()
    common_args(ap)
    args = ap.parse_args()
    exp = experiment(args.exp_name)
    stats = {}
    for mode in modes(args.mode):
        rows = validate(args.data, exp, mode)
        stats[mode] = {"all": summarize(rows.values())}
        for subset in sorted({r.subset for r in rows.values()}):
            stats[mode][subset] = summarize(r for r in rows.values() if r.subset == subset)
        print(mode, stats[mode]["all"])
    report = {"errors": 0, "modes": stats}
    (exp / f"audit_{args.mode}.json").write_text(json.dumps(report, indent=2))
    print("0 errors")


if __name__ == "__main__":
    main()
