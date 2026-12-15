import json
import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from agents.blind_critic import DirectBlindCritic, compute_composite_score, decide_action
from agents.executor import CoModalExecutor
from agents.parser import ConstraintQueryParser
from agents.strategist_router import StrategistRouter
from backends.llm_vlm import Chat
from pipeline.observer import note, observer
from retriever.internal_kb import Bundle, StrictIsolatedRetriever
from schemas.dataset_io import ICLExample, Identity
from schemas.prediction_io import MODES, PredictionOutput, Round


class Pipeline:
    def __init__(self, cfg, data, exp, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.cfg, self.mode = cfg, mode
        if (
            mode in ("full_adaptive", "always_generate")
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

    def _run(self, s, chat, work):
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
                s, parsed, bundle, mode != "always_generate", pure=mode == "pure_retrieval"
            )
            initial = final = plan.image_route
            draft = executor.generate_text_and_image(s, parsed, bundle, plan)

        passed = False
        if reviewed:
            candidates = []
            for n in range(1, cfg.max_reflection_rounds + 1):
                blind = critic.blind_evaluate(
                    background=s.background,
                    proposition=s.proposition,
                    language=s.language,
                    text=draft.text,
                    image_path=draft.path,
                )
                verdict = decide_action(blind, s.stance, plan.image_route)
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
                if record.action == "FALLBACK_TO_GENERATE":
                    if plan.image_route == "RETRIEVE_DISPLAY":
                        fallback = record.reason
                    plan = router.replan_for_generation(s, parsed, bundle, plan, record, adaptive)
                    draft = executor.generate_text_and_image(s, parsed, bundle, plan, n, draft, record)
                elif record.action == "REVISE_TEXT_ONLY":
                    text = executor.revise_text(s, parsed, plan, draft.item, draft, record)
                    draft = replace(draft, text=text)
                else:
                    draft = executor.revise_image(s, plan, draft.text, n, record)
            best, draft, plan = max(candidates, key=lambda row: row[0].score)
            best.selected = True
            final = plan.image_route
            passed = best.action == "PASS"

        video = video_item = None
        if cfg.enable_video and (not reviewed or passed):
            video, video_item = executor.produce_video(plan, bundle, draft, mode)
        video_route = "RETRIEVE_VIDEO" if video_item else ("I2V_FROM_IMAGE" if video else "NONE")

        def save(path, kind, retrieved):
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

        if executor.generation_log:
            logs = self.dest / "generation"
            logs.mkdir(exist_ok=True)
            report = dict(
                rounds=executor.generation_log,
                final_route=final,
                final_draft=draft.path.name if not draft.item else None,
            )
            (logs / (s.sample_id + ".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2))
        # Keep provenance outside the strict D2 schema.
        sources = [r.model_dump() for r in bundle.texts + bundle.media if r.source_url]
        if sources:
            directory = self.dest / "sources"
            directory.mkdir(exist_ok=True)
            (directory / (s.sample_id + ".json")).write_text(json.dumps(sources, ensure_ascii=False))

        def name(role, mock):
            return "mock-" + role if mock else getattr(cfg, role + "_model")

        return PredictionOutput(
            **s.model_dump(include=set(Identity.model_fields)),
            method=mode,
            output=dict(
                text=draft.text,
                image_path=save(draft.path, "images", draft.item),
                image_source="retrieved" if draft.item else ("generated" if draft.path else "none"),
                video_path=save(video, "videos", video_item),
                video_source="retrieved" if video_item else ("i2v_generated" if video else "none"),
            ),
            routing_telemetry=dict(
                image_initial_route=initial,
                image_final_route=final,
                video_final_route=video_route,
                visual_relation=plan.visual_relation if plan else None,
                selected_kb_image_id=draft.item.media_id if draft.item else None,
                selected_kb_video_id=video_item.media_id if video_item else None,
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
                critic_history=history,
            ),
            runtime_meta=dict(
                llm_model=name("llm", cfg.mock_llm),
                vlm_critic_model=name("vlm_critic", cfg.mock_llm),
                t2i_model=name("t2i", cfg.mock_media),
                i2v_model=name("i2v", cfg.mock_media),
                latency_sec=round(time.monotonic() - start, 4),
                total_tokens=chat.tokens,
            ),
        )
