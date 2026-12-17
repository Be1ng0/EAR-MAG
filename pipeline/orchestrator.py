import json
import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from agents.blind_critic import DirectBlindCritic, compute_composite_score, decide_action
from agents.executor import CoModalExecutor
from agents.parser import ConstraintQueryParser
from agents.strategist_router import StrategistRouter, eligible
from backends.llm_vlm import Chat
from pipeline.observer import note, observer
from retriever.internal_kb import Bundle, StrictIsolatedRetriever
from schemas.dataset_io import ICLExample, Identity
from schemas.prediction_io import MODES, PredictionOutput, Round


def _next_retrieved_candidate(bundle, sample, current_item, tried_media_ids, rejected_record_ids):
    excluded_media = set(tried_media_ids)
    excluded_records = set(rejected_record_ids)
    if current_item is not None:
        excluded_media.add(current_item.media_id)
        excluded_records.add(current_item.record_id)
    for item in eligible(bundle.images, sample):
        if item.media_id not in excluded_media and item.record_id not in excluded_records:
            return item
    return None


def _next_retrieved_video_candidate(
    bundle, sample, current_item, tried_media_ids, rejected_record_ids
):
    excluded_media = set(tried_media_ids)
    excluded_records = set(rejected_record_ids)
    if current_item is not None:
        excluded_media.add(current_item.media_id)
        excluded_records.add(current_item.record_id)
    for item in eligible(bundle.videos, sample):
        if item.media_id not in excluded_media and item.record_id not in excluded_records:
            return item
    return None


def _video_route_from_draft(draft) -> str:
    if draft.path is None:
        return "NONE"
    if draft.item is not None:
        return "RETRIEVE_VIDEO"
    if draft.video_source == "i2v_generated":
        return "REFERENCE_VIDEO"
    return "T2V_DIRECT"


def check_batch(data, cfg, mode):
    batch = Path(data) / "batch.json"
    if not batch.exists() or mode == "zero_shot" or (cfg.mock_llm and cfg.mock_media):
        return
    if not json.loads(batch.read_text())["kb_ready"]:
        raise ValueError("论文评测缺少独立检索库，请用 --kb 重新导入或仅运行 zero_shot")


class Pipeline:
    def __init__(self, cfg, data, exp, mode):
        if mode not in MODES:
            raise ValueError(mode)
        check_batch(data, cfg, mode)
        self.cfg, self.mode = cfg, mode
        if (
            mode in ("full_adaptive", "always_generate")
            and getattr(cfg, "target_modality", "image") == "image"
            and cfg.generation_candidates > 1
            and not (cfg.mock_media or cfg.mock_llm)
        ):
            from backends.clip_local import load_clip

            load_clip(cfg.clip_dir)
        self.kb = Path(data) / "internal_media_kb"
        self.exp = Path(exp)
        self.dest = self.exp / mode
        self.dest.mkdir(parents=True, exist_ok=True)
        if mode != "zero_shot":
            self.retriever = StrictIsolatedRetriever(self.kb, cfg)
            examples = Path(data) / "icl_examples.json"
            self.examples = (
                [ICLExample.model_validate(r).model_dump() for r in json.loads(examples.read_text())]
                if examples.exists()
                else []
            )

    def run_sample(self, s):
        chat = Chat(self.cfg)
        try:
            with tempfile.TemporaryDirectory(dir=self.dest) as temp:
                return self._run(s, chat, Path(temp))
        finally:
            chat.close()

    def _save_media(self, s, work, path, kind, retrieved):
        if path is None:
            return None
        ext = path.suffix.lower() if retrieved else (".png" if kind == "images" else ".mp4")
        dest = self.dest / kind / (s.sample_id + ext)
        dest.parent.mkdir(exist_ok=True)
        if retrieved:
            temp = work / ("copy" + ext)
            shutil.copyfile(path, temp)
            path = temp
        if observer.get() is None:
            path.replace(dest)
        else:
            shutil.copyfile(path, dest)
        return dest.relative_to(self.exp.parent.parent).as_posix()

    def _model_name(self, role, mock):
        return "mock-" + role if mock else getattr(self.cfg, role + "_model")

    def _run(self, s, chat, work):
        if getattr(self.cfg, "target_modality", "image") == "video":
            return self._run_video(s, chat, work)
        start = time.monotonic()
        mode, cfg = self.mode, self.cfg
        executor = CoModalExecutor(chat, self.kb, work, adaptive=mode == "full_adaptive")
        critic = DirectBlindCritic(chat)
        router = StrategistRouter(chat)
        adaptive = mode == "full_adaptive"
        reviewed = adaptive or mode == "always_generate"
        history = []
        fallback = None
        plan = None
        bundle = Bundle(leakage_check_passed=True)
        if mode == "zero_shot":
            draft = executor.zero_shot(s)
            initial = final = "PLAN_GENERATE"
        else:
            parsed = ConstraintQueryParser(chat).run(s, self.examples)
            bundle = self.retriever.retrieve(
                s, parsed, cfg.enable_web_search and mode != "always_generate"
            )
            if not bundle.leakage_check_passed:
                raise ValueError("Isolation check failed")
            assert bundle.leakage_check_passed is True
            plan = router.plan(
                s,
                parsed,
                bundle,
                mode != "always_generate",
                pure=mode == "pure_retrieval",
                kb_root=self.kb,
            )
            initial = final = plan.image_route
            draft = executor.generate_text_and_image(s, parsed, bundle, plan)

        passed = False
        if reviewed:
            candidates = []
            tried_media_ids = set()
            rejected_record_ids = set()
            retrieved_switches = 0
            for n in range(1, cfg.max_reflection_rounds + 1):
                if draft.item is not None:
                    tried_media_ids.add(draft.item.media_id)
                blind = critic.blind_evaluate(
                    background=s.background,
                    proposition=s.proposition,
                    language=s.language,
                    text=draft.text,
                    image_path=draft.path,
                )
                alt_item = (
                    _next_retrieved_candidate(
                        bundle, s, draft.item, tried_media_ids, rejected_record_ids
                    )
                    if plan.image_route == "RETRIEVE_DISPLAY"
                    and n < cfg.max_reflection_rounds
                    and retrieved_switches < 1
                    else None
                )
                verdict = decide_action(
                    blind,
                    s.stance,
                    plan.image_route,
                    has_alternative_retrieved=alt_item is not None,
                )
                record = Round(
                    **blind.model_dump(),
                    **verdict.model_dump(),
                    round=n,
                    route=plan.image_route,
                    score=compute_composite_score(blind, s.stance),
                )
                note("verdict", record.model_dump(exclude={"selected"}))
                history.append(record)
                candidates.append((record, draft, plan))
                if record.action == "PASS" or n == cfg.max_reflection_rounds:
                    break
                if record.action == "SWITCH_RETRIEVED_IMAGE" and alt_item is not None:
                    if draft.item is not None:
                        tried_media_ids.add(draft.item.media_id)
                        rejected_record_ids.add(draft.item.record_id)
                        executor.reject_item(draft.item)
                    retrieved_switches += 1
                    plan = plan.model_copy(
                        update=dict(
                            image_route="RETRIEVE_DISPLAY",
                            selected_media_id=alt_item.media_id,
                            visual_decision="direct_display",
                            reference_media_ids=[],
                            route_reason=f"switch retrieved image after {record.reason}",
                        )
                    )
                    draft = executor.generate_text_and_image(s, parsed, bundle, plan, n, draft, record)
                elif record.action == "FALLBACK_TO_GENERATE":
                    if plan.image_route == "RETRIEVE_DISPLAY":
                        fallback = record.reason
                        if draft.item is not None:
                            tried_media_ids.add(draft.item.media_id)
                            rejected_record_ids.add(draft.item.record_id)
                            executor.reject_item(draft.item)
                    plan = router.replan_for_generation(
                        s,
                        parsed,
                        bundle,
                        plan,
                        record,
                        adaptive,
                        kb_root=self.kb,
                        rejected=executor.rejected_items,
                    )
                    draft = executor.generate_text_and_image(s, parsed, bundle, plan, n, draft, record)
                elif record.action == "REVISE_TEXT_ONLY":
                    text = executor.revise_text(s, parsed, plan, draft.item, draft, record)
                    draft = replace(draft, text=text)
                else:
                    draft = executor.revise_image(s, plan, draft.text, n, record)
            if len(candidates) > 1:
                first = candidates[0][1]
                snapshots = self.dest / "first_draft"
                snapshots.mkdir(exist_ok=True)
                original = snapshots / (s.sample_id + first.path.suffix.lower())
                shutil.copyfile(first.path, original)
                (snapshots / (s.sample_id + ".json")).write_text(
                    json.dumps(dict(text=first.text, image=original.name), ensure_ascii=False)
                )
            best, draft, plan = max(candidates, key=lambda row: row[0].score)
            best.selected = True
            final = plan.image_route
            passed = best.action == "PASS"

        video = video_item = None
        if cfg.enable_video and (not reviewed or passed):
            video, video_item = executor.produce_video(plan, bundle, draft, mode)
        video_route = "RETRIEVE_VIDEO" if video_item else ("I2V_FROM_IMAGE" if video else "NONE")

        def save(path, kind, retrieved):
            return self._save_media(s, work, path, kind, retrieved)

        if executor.generation_log:
            logs = self.dest / "generation"
            logs.mkdir(exist_ok=True)
            report = dict(
                rounds=executor.generation_log,
                final_route=final,
                final_draft=draft.path.name if draft.path and not draft.item else None,
            )
            (logs / (s.sample_id + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        # Keep provenance outside the strict D2 schema.
        sources = [r.model_dump() for r in bundle.texts + bundle.media if r.source_url]
        if sources:
            directory = self.dest / "sources"
            directory.mkdir(exist_ok=True)
            (directory / (s.sample_id + ".json")).write_text(json.dumps(sources, ensure_ascii=False))

        return PredictionOutput(
            **s.model_dump(include=set(Identity.model_fields)),
            language=s.language,
            method=mode,
            output=dict(
                text=draft.text,
                image_path=save(draft.path, "images", bool(draft.item)),
                image_source="retrieved" if draft.item else ("generated" if draft.path else "none"),
                video_path=save(video, "videos", bool(video_item)),
                video_source="retrieved" if video_item else ("i2v_generated" if video else "none"),
            ),
            routing_telemetry=dict(
                output_modality="image",
                image_initial_route=initial,
                image_final_route=final,
                video_final_route=video_route,
                visual_decision=plan.visual_decision if plan else "text_only_generate",
                visual_relation=plan.visual_relation if plan else None,
                selected_kb_image_id=draft.item.media_id if draft.item else None,
                selected_kb_video_id=video_item.media_id if video_item else None,
                reference_media_ids=plan.reference_media_ids if plan else [],
                fallback_triggered=fallback is not None,
                fallback_reason=fallback,
                reflection_rounds=len(history),
                internal_critic_passed=passed,
                leakage_check_passed=bundle.leakage_check_passed,
            ),
            trace=dict(
                chosen_aspect=plan.chosen_aspect if plan else None,
                retrieved_text_ids=[r.record_id for r in bundle.texts],
                retrieved_media_ids=[r.media_id for r in bundle.media],
                image_prompt=draft.prompt,
                video_motion_prompt=draft.motion if video and not video_item else None,
                visual_reference_notes=plan.visual_reference_notes if plan else None,
                critic_history=history,
            ),
            runtime_meta=dict(
                llm_model=self._model_name("llm", cfg.mock_llm),
                vlm_critic_model=self._model_name("vlm_critic", cfg.mock_llm),
                t2i_model=self._model_name("t2i", cfg.mock_media),
                i2v_model=self._model_name("i2v", cfg.mock_media),
                latency_sec=round(time.monotonic() - start, 4),
                total_tokens=chat.tokens,
            ),
        )

    def _run_video(self, s, chat, work):
        start = time.monotonic()
        mode, cfg = self.mode, self.cfg
        executor = CoModalExecutor(chat, self.kb, work, adaptive=mode == "full_adaptive")
        critic = DirectBlindCritic(chat)
        router = StrategistRouter(chat)
        adaptive = mode == "full_adaptive"
        reviewed = adaptive or mode == "always_generate"
        history = []
        fallback = None
        plan = None
        bundle = Bundle(leakage_check_passed=True)
        if mode == "zero_shot":
            draft = executor.zero_shot_video(s)
            initial = final = "PLAN_GENERATE"
            video_initial = video_final = "T2V_DIRECT"
        else:
            parsed = ConstraintQueryParser(chat).run(s, self.examples)
            bundle = self.retriever.retrieve(
                s, parsed, cfg.enable_web_search and mode != "always_generate"
            )
            if not bundle.leakage_check_passed:
                raise ValueError("Isolation check failed")
            assert bundle.leakage_check_passed is True
            plan = router.plan(
                s,
                parsed,
                bundle,
                mode != "always_generate",
                pure=mode == "pure_retrieval",
                kb_root=self.kb,
            )
            initial = final = plan.image_route
            draft = executor.generate_text_and_video(s, parsed, bundle, plan)
            video_initial = video_final = _video_route_from_draft(draft)

        passed = False
        if reviewed:
            candidates = []
            tried_media_ids = set()
            rejected_record_ids = set()
            retrieved_switches = 0
            for n in range(1, cfg.max_reflection_rounds + 1):
                if draft.item is not None:
                    tried_media_ids.add(draft.item.media_id)
                blind = critic.blind_evaluate_video(
                    background=s.background,
                    proposition=s.proposition,
                    language=s.language,
                    text=draft.text,
                    video_path=draft.path,
                    work_dir=work / f"critic_r{n}",
                )
                alt_item = (
                    _next_retrieved_video_candidate(
                        bundle, s, draft.item, tried_media_ids, rejected_record_ids
                    )
                    if plan.image_route == "RETRIEVE_DISPLAY"
                    and n < cfg.max_reflection_rounds
                    and retrieved_switches < 1
                    else None
                )
                verdict = decide_action(
                    blind,
                    s.stance,
                    plan.image_route,
                    has_alternative_retrieved=alt_item is not None,
                    modality="video",
                )
                record = Round(
                    **blind.model_dump(),
                    **verdict.model_dump(),
                    round=n,
                    route=plan.image_route,
                    score=compute_composite_score(blind, s.stance),
                )
                note("verdict", record.model_dump(exclude={"selected"}))
                history.append(record)
                candidates.append((record, draft, plan))
                if record.action == "PASS" or n == cfg.max_reflection_rounds:
                    break
                if record.action == "SWITCH_RETRIEVED_VIDEO" and alt_item is not None:
                    if draft.item is not None:
                        tried_media_ids.add(draft.item.media_id)
                        rejected_record_ids.add(draft.item.record_id)
                        executor.reject_item(draft.item)
                    retrieved_switches += 1
                    plan = plan.model_copy(
                        update=dict(
                            image_route="RETRIEVE_DISPLAY",
                            video_route="RETRIEVE_DISPLAY",
                            selected_media_id=None,
                            selected_video_id=alt_item.media_id,
                            visual_decision="direct_display",
                            reference_media_ids=[],
                            visual_reference_notes=None,
                            route_reason=f"switch retrieved video after {record.reason}",
                        )
                    )
                    draft = executor.generate_text_and_video(s, parsed, bundle, plan, n, draft, record)
                elif record.action == "FALLBACK_TO_GENERATE":
                    if plan.image_route == "RETRIEVE_DISPLAY":
                        fallback = record.reason
                        if draft.item is not None:
                            tried_media_ids.add(draft.item.media_id)
                            rejected_record_ids.add(draft.item.record_id)
                            executor.reject_item(draft.item)
                    plan = router.replan_for_generation(
                        s,
                        parsed,
                        bundle,
                        plan,
                        record,
                        adaptive,
                        kb_root=self.kb,
                        rejected=executor.rejected_items,
                    )
                    draft = executor.generate_text_and_video(s, parsed, bundle, plan, n, draft, record)
                elif record.action == "REVISE_TEXT_ONLY":
                    text = executor.revise_text(s, parsed, plan, draft.item, draft, record)
                    draft = replace(draft, text=text)
                else:
                    draft = executor.revise_video(
                        s, plan, draft.text, n, record, ref_paths=executor.video_ref_paths
                    )
            if len(candidates) > 1 and candidates[0][1].path is not None:
                first = candidates[0][1]
                snapshots = self.dest / "first_draft"
                snapshots.mkdir(exist_ok=True)
                original = snapshots / (s.sample_id + first.path.suffix.lower())
                shutil.copyfile(first.path, original)
                (snapshots / (s.sample_id + ".json")).write_text(
                    json.dumps(dict(text=first.text, video=original.name), ensure_ascii=False)
                )
            best, draft, plan = max(candidates, key=lambda row: row[0].score)
            best.selected = True
            final = plan.image_route
            video_final = _video_route_from_draft(draft)
            passed = best.action == "PASS"

        if executor.generation_log:
            logs = self.dest / "generation"
            logs.mkdir(exist_ok=True)
            report = dict(
                rounds=executor.generation_log,
                final_route=final,
                video_final_route=video_final,
                final_draft=draft.path.name if draft.path and not draft.item else None,
            )
            (logs / (s.sample_id + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        all_media = list(
            {r.media_id: r for r in [*bundle.media, *bundle.video_keyframes.values()]}.values()
        )
        sources = [r.model_dump() for r in bundle.texts + all_media if r.source_url]
        if sources:
            directory = self.dest / "sources"
            directory.mkdir(exist_ok=True)
            (directory / (s.sample_id + ".json")).write_text(json.dumps(sources, ensure_ascii=False))

        video_source = (
            "retrieved"
            if draft.item
            else (draft.video_source or ("t2v_generated" if draft.path else "none"))
        )
        return PredictionOutput(
            **s.model_dump(include=set(Identity.model_fields)),
            language=s.language,
            method=mode,
            output=dict(
                text=draft.text,
                image_path=None,
                image_source="none",
                video_path=self._save_media(s, work, draft.path, "videos", bool(draft.item)),
                video_source=video_source,
            ),
            routing_telemetry=dict(
                output_modality="video",
                image_initial_route=initial,
                image_final_route=final,
                video_initial_route=video_initial,
                video_final_route=video_final,
                visual_decision=plan.visual_decision if plan else "text_only_generate",
                visual_relation=plan.visual_relation if plan else None,
                selected_kb_image_id=None,
                selected_kb_video_id=draft.item.media_id if draft.item else None,
                reference_media_ids=plan.reference_media_ids if plan else [],
                fallback_triggered=fallback is not None,
                fallback_reason=fallback,
                reflection_rounds=len(history),
                internal_critic_passed=passed,
                leakage_check_passed=bundle.leakage_check_passed,
            ),
            trace=dict(
                chosen_aspect=plan.chosen_aspect if plan else None,
                retrieved_text_ids=[r.record_id for r in bundle.texts],
                retrieved_media_ids=[r.media_id for r in bundle.media],
                image_prompt=None,
                video_prompt=draft.prompt,
                video_motion_prompt=draft.motion if draft.path and not draft.item else None,
                visual_reference_notes=plan.visual_reference_notes if plan else None,
                critic_history=history,
            ),
            runtime_meta=dict(
                llm_model=self._model_name("llm", cfg.mock_llm),
                vlm_critic_model=self._model_name("vlm_critic", cfg.mock_llm),
                t2i_model=self._model_name("t2i", cfg.mock_media),
                i2v_model=self._model_name("i2v", cfg.mock_media),
                latency_sec=round(time.monotonic() - start, 4),
                total_tokens=chat.tokens,
            ),
        )
