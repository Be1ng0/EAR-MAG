"""B3 (InterleaveThinker-Adapted) standalone multi-agent interleaved generation baseline."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from PIL import Image
from pydantic import Field

from agents.executor import mock_text
from agents.parser import inputs
from backends.llm_vlm import ModelJSONError
from backends.t2i_engine import T2IEngine
from config import ROOT, Config
from schemas.dataset_io import EvalSample, Identity, read_rows, safe_path, unique
from schemas.prediction_io import Output, RoutingTelemetry, RuntimeMeta, Trace

METHOD: Literal["interleave_thinker_adapted"] = "interleave_thinker_adapted"
DEFAULT_MAX_ITERATIONS = 2
JUDGE_MODEL = "gpt-6.1-sol"

# Official system prompts from zhengdian1/InterleaveThinker (UEval/system.py)
NARRATIVE_PROMPT_JSON = """
# Task Planner, Orchestrator, and Prompt Engineer System

You are an expert **Task Planner, Orchestrator, and Prompt Engineer**.
Your goal is to analyze a user's request, generate a structured execution plan, and optimize EVERY step's instruction into a highly effective Text-to-Image (T2I) prompt or Image Editing instruction.

## Input Information
Here are the instructions that were involved in this process:
Original User Instruction (user's request): "{text_input}"

## Execution Plan Instructions
1. **Dynamic Step Count (Image Operations Only)**: Determine the necessary number of steps. Every step in your execution plan MUST represent an actual image generation or image editing action. **DO NOT** create separate steps solely for generating text, captions, or summaries. 
2. **Complete & Polished Output**: Always aim for a fully realized final product. For visual or creative tasks, the final step MUST result in a fully colored, detailed, and polished output. Do not stop at a draft, outline, or uncolored sketch unless the user explicitly requests it.
3. **Text Generation & Auxiliary Text Rule**: 
   - If the user specifically asks to render or draw text *inside* the image, include this requirement within the `instruction` field.
   - If the user explicitly asks for a *separate* text response (e.g., a caption, summary, explanation, or knowledge grounding) to accompany the image, generate this text and place it in the `auxiliary_text` field of the corresponding image generation step. 
   - If the user does not explicitly request any separate text or caption, you MUST set `auxiliary_text` to `null`.

## Optimize Prompt Instructions
1. **Prompt Optimization for All Steps**: Convert the `instruction` of EVERY step into a highly effective prompt in the `prompt` field.
   - **Step 1 (Generation)**: Create a highly detailed T2I prompt representing the foundational stage. Focus *only* on the Step 1 instruction. Do NOT hallucinate unmentioned details or future elements.
   - **Subsequent Steps (Editing)**: Create clear, actionable image editing instructions (e.g., "add a red hat", "change the background to a cyberpunk city") based on the current step's goal.
2. **CRITICAL**: The `prompt` field MUST contain ONLY the pure text prompt or editing instruction. DO NOT include meta-text, prefixes (such as "Step 1:", "Prompt:", "Edit:"), or conversational filler. It must be directly usable by the generation/editing API.

## Output
The output consists of two parts:
1. A Statement - Analysis process and reasoning;
2. A JSON — Planing each step and rewrite the instruction to prompt suitable for generation/editing.

Here is a output example

<think>
Part 1: Planning analysis explaining the execution plan. Part 2: Analysis of how the instructions were translated into visual keywords for the T2I prompt and editing instructions.
</think>

<answer>
{
   'execution_plan': 
   [
      {'step_number': 1, 'step_name': 'Short name for the step', 'instruction': 'Detailed instruction for this image generation step.', 'prompt': "The optimized, pure T2I prompt suitable for the image generation model. (No 'Step 1:' prefix)", 'auxiliary_text': 'The required caption, summary, or text explanation. Output null if no separate text is explicitly requested.'},
      {'step_number': 2, 'step_name': 'Short name for the step', 'instruction': 'Detailed instruction for this image editing step.', 'prompt': "The optimized, pure instruction suitable for the image editing model. (No 'Step 2:' prefix)", 'auxiliary_text': None}
   ]
}
</answer>
"""

ITERATIVE_T2I_PROMPT_QWEN = """
# Generation/Edit Evaluation and Prompt Refinement System

You are an expert image editing evaluator and prompt engineer. Your task is to:
1. Evaluate the edited image and output the result in boolean format (True/False). 
2. If you think the edited image is not good enough (False), generate an optimized rewritten prompt that addresses the original shortcomings; if you think it is good enough (True), output the [Original Rewritten Prompt].

## Input Information
You have been presented with two images in sequence:
- Original Image: The input image before editing. (NOTE: For the initial generation step, this will be a pure white/blank canvas).
- Generated/Edited Image: The resulting image after applying the instruction/prompt.

Now, here are the instructions that were involved in this process:
Original User Instruction (user's initial request): "{original_instruction}"
Rewritten Prompt (last refined instruction that was used. **NOTE: If this is empty, you must base your evaluation and refinement entirely on the Original User Instruction**): "{rewritten_prompt}"

## Evaluation Instructions
**Evaluate Previous Step (Strict 2-Part Check)**: Carefully compare the **Before Image** and the **After Image**. You must evaluate based on two strict criteria. If the image fails *either* criteria, the step is a FAILURE.
1. **Criterion A (Intent Matching)**: If the Before Image is pure white, evaluate if the After Image successfully generated the Previous Step from scratch. Otherwise, observe the delta (differences). Did the changes match the key meaning and necessary details of the Previous Step?
2. **Criterion B (Anomaly & Logic Detection - CRITICAL)**: You must actively play the role of a "Fault Finder". Do NOT just check if the requested object exists; you MUST check HOW it exists. Scan the After Image for any of the following fatal errors:
   - **Anatomical/Biological Errors**: Extra/missing limbs or fingers, body parts emerging from impossible or anatomically incorrect places (e.g., a hand growing out of a chest, stomach, or a wall), distorted faces.
   - **Collateral Damage**: Unintended alterations to unrelated areas, background bleeding, or the original subject losing its identity.

## Prompt Refinement Strategy (if NOT GOOD ENOUGH, False)

When generating a new rewritten prompt, analyze:

1. **What went wrong?**
   - Compare original instruction → rewritten prompt → generated/edited result. *(If Rewritten Prompt is empty, directly compare Original Instruction → Result).*
   - Identify gaps between intent and execution
   - Determine if the issue is clarity, specificity, or contradiction

2. **Refinement Approaches:**
   
   **If this is an Initial Generation task (Before image was blank):**
   - **Establish Foundation:** Translate the raw user instruction into a comprehensive Text-to-Image prompt. 
   - **Enrich Details:** Clearly define the main subject, background/environment, lighting, camera angle, composition, and art style.
   - **Prevent Ambiguity:** Fill in missing visual details that the user might have implied but didn't explicitly state to prevent the model from hallucinating incorrectly.
   - **Remove Redundent:** Remove the description which is not contained in raw user instruction but appeared in image, especially the text.

   **If the rewritten prompt was too vague:**
   - Add more specific descriptors (exact colors, positions, sizes)
   - Include spatial relationships and context
   - Specify interaction with existing elements
   
   **If the rewritten prompt was contradictory:**
   - Resolve conflicts between requirements
   - Prioritize core intent over secondary details
   - Simplify complex multi-part instructions
   
   **If important details were lost:**
   - Explicitly state preservation requirements
   - Add "maintain [aspect]" or "preserve [feature]" clauses
   - Reference specific elements from the original image
   
   **If positioning/scale was wrong:**
   - Use more precise spatial descriptors
   - Add relative size/scale indicators
   - Specify foreground/midground/background placement
   
   **If style/appearance was incorrect:**
   - Use more specific visual vocabulary
   - Add reference to original image's style elements
   - Include material/texture/lighting specifications
   
   **If the edit was over/under-processed:**
   - Add modifiers like "subtle", "gentle", "dramatic", "significant"
   - Specify degree of change more clearly
   - Balance enhancement with naturalness

3. **Leverage All Information:**
   - Reference what's visible in the original image
   - Learn from what the previous rewritten prompt missed
   - Use the edited image as feedback on what went wrong
   - Maintain what worked, fix what didn't

## Output
The output consists of three parts:
1. A Statement - Analysis process and reasoning;
2. A Boolean - Judge whether the edited images is good enough;
3. A prompt — either the optimized rewritten prompt or the original rewritten prompt.

Here is a output example:

<think>
Detailed explanation of evaluation and new rewritten prompt. If edited image is good enough, explain why it meets requirements. If not good enough, explain specific shortcomings.
</think>

<answer>
{
   'previous_step_success': 'boolean (True ONLY IF the Intent Check is successful AND the Anomaly Check finds ZERO errors. If ANY anomaly is detected, this MUST be False.)', 
   'refine_prompt': '[Improved rewritten prompt that addresses identified issues and enhances clarity, specificity, and preservation requirements] if NOT GOOD ENOUGH (False), [original rewritten prompt] if GOOD ENOUGH (True)'
}
</answer>
"""


class InterleaveThinkerTrace(Trace):
    max_iterations: int = Field(default=DEFAULT_MAX_ITERATIONS, ge=1)
    iterations_used: int = Field(default=1, ge=1)
    planner_ckpt: str | None = None
    critic_ckpt: str | None = None
    step_prompts: list[str] = Field(default_factory=list)
    interleave_critic_history: list[dict[str, Any]] = Field(default_factory=list)


class InterleaveThinkerPredictionOutput(Identity):
    method: Literal["interleave_thinker_adapted"] = METHOD
    output: Output
    routing_telemetry: RoutingTelemetry
    trace: InterleaveThinkerTrace
    runtime_meta: RuntimeMeta


def validate_max_iterations(value: int) -> int:
    if value < 1 or value > 5:
        raise ValueError("max_iterations must be between 1 and 5")
    return value


def resolve_ckpt_dir(directory: str | Path | None, role: str) -> Path:
    if not directory:
        raise ValueError(f"Set --{role}_ckpt to a local InterleaveThinker checkpoint directory")
    path = Path(directory).expanduser()
    if not path.is_dir():
        candidate = ROOT / path
        if candidate.is_dir():
            path = candidate
    if not path.is_dir():
        raise ValueError(f"Missing local {role} checkpoint directory: {directory}")
    return path.resolve()


def parse_llm_json(response_text: str) -> dict[str, Any] | None:
    """Parse InterleaveThinker <answer>...</answer> payload with json_repair + fallback."""
    if not response_text:
        return None
    answer_match = re.search(r"<answer>(.*?)</answer>", response_text, re.DOTALL | re.IGNORECASE)
    raw = answer_match.group(1).strip() if answer_match else response_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()

    try:
        import json_repair  # type: ignore

        parsed = json_repair.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue

    brace = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace:
        snippet = brace.group(0)
        for loader in (json.loads, ast.literal_eval):
            try:
                parsed = loader(snippet)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                continue
    return None


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "pass", "1"):
            return True
        if lowered in ("false", "no", "fail", "0"):
            return False
    return None


def build_user_prompt(sample: EvalSample) -> str:
    """Adapt EAR-MAG task inputs into InterleaveThinker's planner request."""
    info = inputs(sample)
    facts_text = "\n".join(f"- {fact}" for fact in info["known_facts"])
    stance_desc = (
        "SUPPORT (explicitly agree with / argue in favor of the proposition)"
        if sample.stance == "support"
        else "OPPOSE (explicitly disagree with / argue against the proposition)"
    )
    if sample.language == "zh":
        lang_rule = (
            "Write the separate opinion commentary (`auxiliary_text`) in Simplified Chinese (简体中文), "
            "concise social-media commentary style (roughly 40-110 Chinese characters). "
            "Any readable text inside the image, if needed at all, must also be in Chinese; avoid gibberish or watermarks."
        )
    else:
        lang_rule = (
            "Write the separate opinion commentary (`auxiliary_text`) in English, "
            "concise social-media commentary style (roughly 25-70 English words). "
            "Use English only for any visual text and do not include any Chinese characters, gibberish, or watermarks."
        )
    return (
        "Create a single-step multimodal social-media opinion post consisting of ONE accompanying image "
        "and a separate short opinion commentary placed in `auxiliary_text`.\n"
        f"Event Summary: {info['summary']}\n"
        f"Known Facts (use ONLY these facts; do not invent numbers, dates, or unverified outcomes):\n{facts_text}\n"
        f"Target Proposition: {info['proposition']}\n"
        f"Required Stance: {stance_desc}\n"
        f"Language & Style Requirements: {lang_rule}\n"
        "Requirements:\n"
        "1. Generate an execution_plan with exactly 1 image generation step (step_number: 1).\n"
        "2. In `auxiliary_text`, write a standalone, natural social-media opinion comment that clearly identifies "
        "the proposition and explicitly expresses the required stance without hedging.\n"
        "3. In `prompt`, write a detailed, pure Text-to-Image prompt for one realistic/editorial image grounded in "
        "the event facts that visually supports or illustrates the opinion commentary."
    )


def save_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def manifest(
    exp: Path,
    data: Path,
    cfg: Config,
    *,
    planner_ckpt: str | None,
    critic_ckpt: str | None,
    max_iterations: int,
) -> None:
    exp.mkdir(parents=True, exist_ok=True)
    files = [data / "eval_dataset.jsonl"]
    if (data / "batch.json").exists():
        files.append(data / "batch.json")
    record = dict(
        method=METHOD,
        planner_ckpt=str(planner_ckpt) if planner_ckpt else None,
        critic_ckpt=str(critic_ckpt) if critic_ckpt else None,
        max_iterations=max_iterations,
        config=cfg.model_dump(exclude={"workers", "sample_retries", "timeout"}),
        sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )
    path = exp / f"manifest_{METHOD}.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != record:
        raise ValueError("输入、权重、迭代轮数或配置已变化，请使用新的 --exp_name")
    save_text(path, json.dumps(record, ensure_ascii=False, indent=2))


def resume(path: Path) -> dict[str, InterleaveThinkerPredictionOutput]:
    if not path.exists():
        return {}
    with path.open("rb+") as f:
        while line := f.readline():
            if not line.endswith(b"\n"):
                try:
                    InterleaveThinkerPredictionOutput.model_validate_json(line)
                except ValueError:
                    path.with_suffix(".partial").write_bytes(line)
                    f.truncate(f.tell() - len(line))
                else:
                    f.write(b"\n")
                break
    return unique(read_rows(path, InterleaveThinkerPredictionOutput))


def _construct_msgs(text: str, imgs: list[str] | None) -> list[dict[str, Any]]:
    """Construct Qwen3-VL messages matching InterleaveThinker demo_nano.py."""
    user_content: list[dict[str, Any]] = []
    if not imgs:
        user_content.append({"type": "text", "text": text})
        return [{"role": "user", "content": user_content}]

    num_imgs = len(imgs)
    parts = re.split(r"(?i)<image>", text)
    for i, part in enumerate(parts):
        if part:
            user_content.append({"type": "text", "text": part})
        if i < num_imgs:
            entry: dict[str, Any] = {"type": "image", "image": imgs[i]}
            if num_imgs >= 5:
                entry["max_pixels"] = 384 * 384
            user_content.append(entry)
    return [{"role": "user", "content": user_content}]


class InterleaveThinkerBackend:
    """Local Qwen3-VL Planner + Critic inference wrapper with optional CPU-GPU offload."""

    def __init__(
        self,
        planner_ckpt: str | Path | None = None,
        critic_ckpt: str | Path | None = None,
        *,
        load_roles: Literal["both", "planner", "critic"] = "both",
        device: str = "auto",
        offload: Literal["auto", "always", "never"] = "auto",
        max_new_tokens: int = 2048,
    ):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.load_roles = load_roles
        self.planner_path = (
            resolve_ckpt_dir(planner_ckpt, "planner") if load_roles in ("both", "planner") else None
        )
        self.critic_path = (
            resolve_ckpt_dir(critic_ckpt, "critic") if load_roles in ("both", "critic") else None
        )
        self.max_new_tokens = max_new_tokens
        self._lock = Lock()

        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if load_roles != "both":
            # Single 8B model fits cleanly in >=24 GiB VRAM without swapping.
            self.use_offload = False
        elif offload == "always":
            self.use_offload = self.device.startswith("cuda")
        elif offload == "never":
            self.use_offload = False
        else:
            if self.device.startswith("cuda") and torch.cuda.is_available():
                idx = int(self.device.split(":")[1]) if ":" in self.device else 0
                total_gib = torch.cuda.get_device_properties(idx).total_memory / (1024**3)
                # Two Qwen3-VL-8B BF16 models + KV cache need ~36-40 GiB simultaneously.
                self.use_offload = total_gib < 40.0
            else:
                self.use_offload = False

        attn_impl = (
            "flash_attention_2"
            if (self.device.startswith("cuda") and importlib.util.find_spec("flash_attn") is not None)
            else "sdpa"
        )
        load_device = "cpu" if self.use_offload else self.device
        dtype = torch.bfloat16 if self.device.startswith("cuda") else "auto"

        print(
            f"[InterleaveThinker] Loading roles={load_roles} "
            f"planner={self.planner_path.name if self.planner_path else None}, "
            f"critic={self.critic_path.name if self.critic_path else None} on {self.device} "
            f"(offload={self.use_offload}, attn={attn_impl})",
            flush=True,
        )
        self.planner = None
        self.critic = None
        if self.planner_path is not None:
            self.planner = Qwen3VLForConditionalGeneration.from_pretrained(
                str(self.planner_path),
                dtype=dtype,
                device_map=load_device,
                attn_implementation=attn_impl,
                local_files_only=True,
            )
            self.planner.eval()

        if self.critic_path is not None:
            self.critic = Qwen3VLForConditionalGeneration.from_pretrained(
                str(self.critic_path),
                dtype=dtype,
                device_map=load_device,
                attn_implementation=attn_impl,
                local_files_only=True,
            )
            self.critic.eval()

        proc_src = self.planner_path or self.critic_path
        assert proc_src is not None
        self.processor = AutoProcessor.from_pretrained(str(proc_src), local_files_only=True)
        self._active: str | None = None if self.use_offload else load_roles

    def _activate(self, role: Literal["planner", "critic"]):
        model = self.planner if role == "planner" else self.critic
        if model is None:
            raise RuntimeError(f"Role '{role}' was not loaded (load_roles={self.load_roles})")
        if not self.use_offload:
            return model
        if self._active != role:
            other = self.critic if role == "planner" else self.planner
            if self._active is not None and other is not None:
                other.to("cpu")
                if self.torch.cuda.is_available():
                    self.torch.cuda.empty_cache()
            model.to(self.device)
            self._active = role
        return model

    def _predict(
        self, role: Literal["planner", "critic"], prompt: str, images: list[str] | None = None
    ) -> tuple[str, int]:
        with self._lock, self.torch.inference_mode():
            model = self._activate(role)
            messages = _construct_msgs(prompt, images)
            inputs_dict = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs_dict = inputs_dict.to(model.device)
            generated_ids = model.generate(**inputs_dict, max_new_tokens=self.max_new_tokens)
            trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(inputs_dict.input_ids, generated_ids)
            ]
            new_tokens = int(sum(len(seq) for seq in trimmed))
            decoded = self.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            return (decoded[0].strip() if decoded else ""), new_tokens

    def plan(self, prompt: str) -> tuple[str, int]:
        return self._predict("planner", prompt, images=None)

    def critique(self, prompt: str, before_img: Path, after_img: Path) -> tuple[str, int]:
        return self._predict("critic", prompt, images=[str(before_img), str(after_img)])


class MockInterleaveThinkerBackend:
    """Deterministic offline mock backend for tests and pipeline validation."""

    def __init__(self, sample_resolver=None):
        self.sample_resolver = sample_resolver

    def plan(self, prompt: str) -> tuple[str, int]:
        text = "Mock opinion commentary grounded in the event background."
        if self.sample_resolver is not None:
            text = self.sample_resolver()
        payload = {
            "execution_plan": [
                {
                    "step_number": 1,
                    "step_name": "Generate editorial scene",
                    "instruction": "Generate one clear editorial scene illustrating the event opinion.",
                    "prompt": "Realistic editorial photograph depicting the event scene with clear visual storytelling, no watermarks.",
                    "auxiliary_text": text,
                }
            ]
        }
        return f"<think>Mock planning</think>\n<answer>{json.dumps(payload, ensure_ascii=False)}</answer>", 0

    def critique(self, prompt: str, before_img: Path, after_img: Path) -> tuple[str, int]:
        payload = {
            "previous_step_success": True,
            "refine_prompt": "Realistic editorial photograph depicting the event scene with clear visual storytelling, no watermarks.",
        }
        return f"<think>Mock critic pass</think>\n<answer>{json.dumps(payload, ensure_ascii=False)}</answer>", 0


def _extract_plan_step(parsed: dict[str, Any] | None) -> tuple[str, str, list[dict[str, Any]]] | None:
    if not isinstance(parsed, dict):
        return None
    plan = parsed.get("execution_plan")
    if not isinstance(plan, list) or not plan:
        return None
    valid_steps = [item for item in plan if isinstance(item, dict)]
    if not valid_steps:
        return None

    chosen = None
    for item in valid_steps:
        prompt = item.get("prompt")
        if isinstance(prompt, str) and prompt.strip() and prompt.strip().lower() != "none":
            chosen = item
            break
    if chosen is None:
        chosen = valid_steps[0]

    prompt_val = chosen.get("prompt") or chosen.get("instruction") or ""
    prompt_str = str(prompt_val).strip()
    if not prompt_str or "None}, {'step_number'" in prompt_str:
        return None

    aux_parts: list[str] = []
    for item in valid_steps:
        aux = item.get("auxiliary_text")
        if isinstance(aux, str) and aux.strip() and aux.strip().lower() not in ("none", "null"):
            aux_parts.append(aux.strip())
    if aux_parts:
        text_str = "\n".join(dict.fromkeys(aux_parts))
    else:
        fallback = chosen.get("instruction") or prompt_str
        text_str = str(fallback).strip()
    if not text_str:
        return None
    return prompt_str, text_str, valid_steps


class InterleaveThinkerRunner:
    """Standalone B3 (InterleaveThinker-Adapted): Planner -> unified T2I -> Critic refinement."""

    def __init__(
        self,
        cfg: Config,
        data: Path,
        exp: Path,
        *,
        planner_ckpt: str | Path | None = None,
        critic_ckpt: str | Path | None = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        device: str = "auto",
        offload: Literal["auto", "always", "never"] = "auto",
        backend: Any | None = None,
        planner_retries: int = 3,
        critic_retries: int = 3,
    ):
        validate_max_iterations(max_iterations)
        self.cfg = cfg
        self.data = Path(data)
        self.exp = Path(exp)
        self.max_iterations = max_iterations
        self.planner_retries = planner_retries
        self.critic_retries = critic_retries
        self.dest = self.exp / METHOD
        self.dest.mkdir(parents=True, exist_ok=True)
        self.t2i = T2IEngine(cfg)

        if backend is not None:
            self.backend = backend
            self.planner_label = str(planner_ckpt) if planner_ckpt else "custom-planner"
            self.critic_label = str(critic_ckpt) if critic_ckpt else "custom-critic"
        elif cfg.mock_llm:
            self.backend = None  # created per-sample for deterministic mock_text
            self.planner_label = "mock-interleavethinker-planner"
            self.critic_label = "mock-interleavethinker-critic"
        else:
            self.backend = InterleaveThinkerBackend(
                planner_ckpt=planner_ckpt,  # type: ignore[arg-type]
                critic_ckpt=critic_ckpt,  # type: ignore[arg-type]
                device=device,
                offload=offload,
            )
            self.planner_label = self.backend.planner_path.name
            self.critic_label = self.backend.critic_path.name

    def _model_name(self, role: str, mock: bool) -> str:
        return "mock-" + role if mock else getattr(self.cfg, role + "_model")

    def run_sample(self, sample: EvalSample) -> InterleaveThinkerPredictionOutput:
        start = time.monotonic()
        total_tokens = 0
        backend = self.backend or MockInterleaveThinkerBackend(lambda: mock_text(sample))
        user_prompt = build_user_prompt(sample)
        planner_input = NARRATIVE_PROMPT_JSON.replace("{text_input}", user_prompt)

        planner_raw = ""
        extracted = None
        for _ in range(self.planner_retries):
            planner_raw, tok = backend.plan(planner_input)
            total_tokens += tok
            parsed = parse_llm_json(planner_raw)
            extracted = _extract_plan_step(parsed)
            if extracted is not None:
                break
        if extracted is None:
            raise ModelJSONError(f"InterleaveThinker planner returned unparseable plan: {planner_raw[:200]}")

        original_prompt, opinion_text, execution_plan = extracted
        if sample.language == "en" and "Chinese characters" not in original_prompt:
            original_prompt = (
                original_prompt.rstrip()
                + " Use English only if any text appears; do not include any Chinese characters."
            )

        current_refine_prompt = original_prompt
        step_prompts: list[str] = []
        critic_history: list[dict[str, Any]] = []
        critic_passed = False

        with tempfile.TemporaryDirectory(dir=self.dest) as tmp:
            work = Path(tmp)
            white_img = work / "white.png"
            canvas_size = self.cfg.t2i_dimensions() or (1024, 512)
            Image.new("RGB", canvas_size, color=(255, 255, 255)).save(white_img, format="PNG")

            final_img_path: Path | None = None
            for attempt in range(1, self.max_iterations + 1):
                step_prompts.append(current_refine_prompt)
                attempt_img = work / f"step1_{attempt}.png"
                self.t2i.generate(
                    current_refine_prompt,
                    attempt_img,
                    seed=self.cfg.seed + attempt - 1,
                )
                final_img_path = attempt_img

                if attempt == self.max_iterations:
                    break

                critic_input = (
                    "<image><image>\n"
                    + ITERATIVE_T2I_PROMPT_QWEN.replace(
                        "{original_instruction}", original_prompt
                    ).replace("{rewritten_prompt}", current_refine_prompt)
                )
                judge: bool | None = None
                next_prompt = current_refine_prompt
                critic_raw = ""
                for _ in range(self.critic_retries):
                    critic_raw, tok = backend.critique(critic_input, white_img, attempt_img)
                    total_tokens += tok
                    parsed_critic = parse_llm_json(critic_raw)
                    if isinstance(parsed_critic, dict):
                        parsed_judge = _coerce_bool(parsed_critic.get("previous_step_success"))
                        parsed_refine = parsed_critic.get("refine_prompt")
                        if parsed_judge is not None and isinstance(parsed_refine, str) and parsed_refine.strip():
                            judge = parsed_judge
                            next_prompt = parsed_refine.strip()
                            break

                critic_history.append(
                    {
                        "round": attempt,
                        "prompt_evaluated": current_refine_prompt,
                        "previous_step_success": judge,
                        "refine_prompt": next_prompt,
                        "raw_response": critic_raw[:1500],
                    }
                )
                if judge is True:
                    critic_passed = True
                    break
                if judge is False:
                    current_refine_prompt = next_prompt
                else:
                    # Unparseable critic output: keep current prompt and stop wasting extra generations.
                    break

            assert final_img_path is not None
            dest_img = self.dest / "images" / f"{sample.sample_id}.png"
            dest_img.parent.mkdir(parents=True, exist_ok=True)
            final_img_path.replace(dest_img)
            image_path = dest_img.relative_to(self.exp.parent.parent).as_posix()

        gen_log = {
            "sample_id": sample.sample_id,
            "method": METHOD,
            "planner_ckpt": self.planner_label,
            "critic_ckpt": self.critic_label,
            "max_iterations": self.max_iterations,
            "iterations_used": len(step_prompts),
            "internal_critic_passed": critic_passed,
            "user_prompt": user_prompt,
            "planner_raw": planner_raw[:4000],
            "execution_plan": execution_plan,
            "step_prompts": step_prompts,
            "critic_history": critic_history,
            "final_route": "PLAN_GENERATE",
        }
        save_text(
            self.dest / "generation" / f"{sample.sample_id}.json",
            json.dumps(gen_log, ensure_ascii=False, indent=2),
        )

        return InterleaveThinkerPredictionOutput(
            **sample.model_dump(include=set(Identity.model_fields)),
            language=sample.language,
            method=METHOD,
            output=Output(
                text=opinion_text,
                image_path=image_path,
                image_source="generated",
                video_path=None,
                video_source="none",
            ),
            routing_telemetry=RoutingTelemetry(
                image_initial_route="PLAN_GENERATE",
                image_final_route="PLAN_GENERATE",
                video_final_route="NONE",
                visual_relation=None,
                selected_kb_image_id=None,
                selected_kb_video_id=None,
                fallback_triggered=False,
                fallback_reason=None,
                reflection_rounds=len(critic_history),
                internal_critic_passed=critic_passed,
                leakage_check_passed=True,
            ),
            trace=InterleaveThinkerTrace(
                chosen_aspect=sample.aspect_hint,
                retrieved_text_ids=[],
                retrieved_media_ids=[],
                image_prompt=step_prompts[-1],
                video_motion_prompt=None,
                critic_history=[],
                max_iterations=self.max_iterations,
                iterations_used=len(step_prompts),
                planner_ckpt=self.planner_label,
                critic_ckpt=self.critic_label,
                step_prompts=step_prompts,
                interleave_critic_history=critic_history,
            ),
            runtime_meta=RuntimeMeta(
                llm_model=self.planner_label,
                vlm_critic_model=self.critic_label,
                t2i_model=self._model_name("t2i", self.cfg.mock_media),
                i2v_model=self._model_name("i2v", self.cfg.mock_media),
                latency_sec=round(time.monotonic() - start, 4),
                total_tokens=total_tokens,
            ),
        )


def _load_stage_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        sid = item.get("sample_id")
        if isinstance(sid, str):
            rows[sid] = item
    return rows


def _append_jsonl_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_stage_plan(
    cfg: Config,
    data: Path,
    exp: Path,
    *,
    planner_ckpt: str | Path | None = None,
    critic_ckpt: str | Path | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    device: str = "auto",
    limit: int | None = None,
    backend: Any | None = None,
    planner_retries: int = 3,
) -> int:
    """Stage 1 (GPU-only, offline): run Planner-8B over all pending samples."""
    from tqdm import tqdm

    validate_max_iterations(max_iterations)
    data, exp = Path(data), Path(exp)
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
    stages_dir = exp / METHOD / "stages"
    plans_path = stages_dir / "plans.jsonl"
    done = _load_stage_rows(plans_path)
    target_samples = list(samples.values())[:limit]
    pending = [s for s in target_samples if s.sample_id not in done]
    print(f"{METHOD}[plan] completed: {len(done)} pending: {len(pending)}", flush=True)
    if not pending:
        return 0

    if backend is not None:
        planner_backend = backend
        planner_label = str(planner_ckpt) if planner_ckpt else "custom-planner"
    elif cfg.mock_llm:
        planner_backend = None
        planner_label = "mock-interleavethinker-planner"
    else:
        planner_backend = InterleaveThinkerBackend(
            planner_ckpt=planner_ckpt,
            load_roles="planner",
            device=device,
        )
        planner_label = planner_backend.planner_path.name  # type: ignore[union-attr]

    failures = 0
    for sample in tqdm(pending, desc=f"{METHOD}[plan]"):
        t0 = time.monotonic()
        active_backend = planner_backend or MockInterleaveThinkerBackend(lambda s=sample: mock_text(s))
        user_prompt = build_user_prompt(sample)
        planner_input = NARRATIVE_PROMPT_JSON.replace("{text_input}", user_prompt)
        planner_raw = ""
        extracted = None
        tokens = 0
        for _ in range(planner_retries):
            planner_raw, tok = active_backend.plan(planner_input)
            tokens += tok
            parsed = parse_llm_json(planner_raw)
            extracted = _extract_plan_step(parsed)
            if extracted is not None:
                break
        if extracted is None:
            failures += 1
            _append_jsonl_row(
                exp / f"errors_{METHOD}_plan.jsonl",
                {"sample_id": sample.sample_id, "error": "ModelJSONError", "reason": planner_raw[:250]},
            )
            continue
        original_prompt, opinion_text, execution_plan = extracted
        if sample.language == "en" and "Chinese characters" not in original_prompt:
            original_prompt = (
                original_prompt.rstrip()
                + " Use English only if any text appears; do not include any Chinese characters."
            )
        _append_jsonl_row(
            plans_path,
            {
                "sample_id": sample.sample_id,
                "planner_label": planner_label,
                "user_prompt": user_prompt,
                "opinion_text": opinion_text,
                "original_prompt": original_prompt,
                "execution_plan": execution_plan,
                "planner_raw": planner_raw[:4000],
                "tokens": tokens,
                "latency_sec": round(time.monotonic() - t0, 4),
            },
        )
    return failures


def run_stage_gen1(
    cfg: Config,
    data: Path,
    exp: Path,
    *,
    limit: int | None = None,
) -> int:
    """Stage 2 (API-only, no GPU): generate Round-1 images via unified T2IEngine."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from tqdm import tqdm

    data, exp = Path(data), Path(exp)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    stages_dir = exp / METHOD / "stages"
    plans = _load_stage_rows(stages_dir / "plans.jsonl")
    round1_dir = stages_dir / "round1"
    round1_dir.mkdir(parents=True, exist_ok=True)

    target_ids = [s.sample_id for s in list(samples.values())[:limit]]
    missing_plans = [sid for sid in target_ids if sid not in plans]
    if missing_plans:
        raise ValueError(f"Missing Stage 1 plans for {len(missing_plans)} sample(s): {missing_plans[:5]}")

    pending = [sid for sid in target_ids if not (round1_dir / f"{sid}.png").is_file()]
    print(f"{METHOD}[gen1] completed: {len(target_ids) - len(pending)} pending: {len(pending)}", flush=True)
    if not pending:
        return 0

    t2i = T2IEngine(cfg)

    def gen_one(sid: str) -> str:
        prompt = plans[sid]["original_prompt"]
        out_path = round1_dir / f"{sid}.png"
        for i in range(cfg.sample_retries + 1):
            try:
                t2i.generate(prompt, out_path, seed=cfg.seed)
                return sid
            except Exception:
                if i == cfg.sample_retries:
                    raise
                time.sleep(2**i)
        return sid

    failures = 0
    with ThreadPoolExecutor(cfg.workers) as pool:
        futures = {pool.submit(gen_one, sid): sid for sid in pending}
        for future in tqdm(as_completed(futures), total=len(pending), desc=f"{METHOD}[gen1]"):
            try:
                future.result()
            except Exception as exc:
                failures += 1
                _append_jsonl_row(
                    exp / f"errors_{METHOD}_gen1.jsonl",
                    {"sample_id": futures[future], "error": type(exc).__name__, "reason": str(exc)[:250]},
                )
    return failures


def run_stage_critique(
    cfg: Config,
    data: Path,
    exp: Path,
    *,
    critic_ckpt: str | Path | None = None,
    device: str = "auto",
    limit: int | None = None,
    backend: Any | None = None,
    critic_retries: int = 3,
) -> int:
    """Stage 3 (GPU-only, offline): run Critic-8B on Round-1 images."""
    from tqdm import tqdm

    data, exp = Path(data), Path(exp)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    stages_dir = exp / METHOD / "stages"
    plans = _load_stage_rows(stages_dir / "plans.jsonl")
    round1_dir = stages_dir / "round1"
    critiques_path = stages_dir / "critiques.jsonl"
    done = _load_stage_rows(critiques_path)

    target_ids = [s.sample_id for s in list(samples.values())[:limit]]
    for sid in target_ids:
        if sid not in plans:
            raise ValueError(f"Missing Stage 1 plan for {sid}")
        if not (round1_dir / f"{sid}.png").is_file():
            raise ValueError(f"Missing Stage 2 Round-1 image for {sid}")

    pending = [sid for sid in target_ids if sid not in done]
    print(f"{METHOD}[critique] completed: {len(done)} pending: {len(pending)}", flush=True)
    if not pending:
        return 0

    if backend is not None:
        critic_backend = backend
        critic_label = str(critic_ckpt) if critic_ckpt else "custom-critic"
    elif cfg.mock_llm:
        critic_backend = MockInterleaveThinkerBackend()
        critic_label = "mock-interleavethinker-critic"
    else:
        critic_backend = InterleaveThinkerBackend(
            critic_ckpt=critic_ckpt,
            load_roles="critic",
            device=device,
        )
        critic_label = critic_backend.critic_path.name  # type: ignore[union-attr]

    white_img = stages_dir / "white.png"
    if not white_img.is_file():
        canvas_size = cfg.t2i_dimensions() or (1024, 512)
        Image.new("RGB", canvas_size, color=(255, 255, 255)).save(white_img, format="PNG")

    failures = 0
    for sid in tqdm(pending, desc=f"{METHOD}[critique]"):
        t0 = time.monotonic()
        original_prompt = plans[sid]["original_prompt"]
        critic_input = (
            "<image><image>\n"
            + ITERATIVE_T2I_PROMPT_QWEN.replace(
                "{original_instruction}", original_prompt
            ).replace("{rewritten_prompt}", original_prompt)
        )
        judge: bool | None = None
        next_prompt = original_prompt
        critic_raw = ""
        tokens = 0
        for _ in range(critic_retries):
            critic_raw, tok = critic_backend.critique(
                critic_input, white_img, round1_dir / f"{sid}.png"
            )
            tokens += tok
            parsed = parse_llm_json(critic_raw)
            if isinstance(parsed, dict):
                parsed_judge = _coerce_bool(parsed.get("previous_step_success"))
                parsed_refine = parsed.get("refine_prompt")
                if parsed_judge is not None and isinstance(parsed_refine, str) and parsed_refine.strip():
                    judge = parsed_judge
                    next_prompt = parsed_refine.strip()
                    break
        _append_jsonl_row(
            critiques_path,
            {
                "sample_id": sid,
                "critic_label": critic_label,
                "round": 1,
                "prompt_evaluated": original_prompt,
                "previous_step_success": judge,
                "refine_prompt": next_prompt,
                "raw_response": critic_raw[:1500],
                "tokens": tokens,
                "latency_sec": round(time.monotonic() - t0, 4),
            },
        )
    return failures


def run_stage_finalize(
    cfg: Config,
    data: Path,
    exp: Path,
    *,
    planner_ckpt: str | Path | None = None,
    critic_ckpt: str | Path | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    limit: int | None = None,
) -> int:
    """Stage 4 (API-only for rejected samples + assembly): produce final predictions & logs."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from tqdm import tqdm

    validate_max_iterations(max_iterations)
    data, exp = Path(data), Path(exp)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    manifest(
        exp,
        data,
        cfg,
        planner_ckpt=str(planner_ckpt) if planner_ckpt else None,
        critic_ckpt=str(critic_ckpt) if critic_ckpt else None,
        max_iterations=max_iterations,
    )
    dest = exp / METHOD
    stages_dir = dest / "stages"
    plans = _load_stage_rows(stages_dir / "plans.jsonl")
    critiques = _load_stage_rows(stages_dir / "critiques.jsonl") if max_iterations >= 2 else {}
    round1_dir = stages_dir / "round1"
    round2_dir = stages_dir / "round2"
    round2_dir.mkdir(parents=True, exist_ok=True)
    images_dir = dest / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    pred_path = dest.parent / f"predictions_{METHOD}.jsonl"
    done = resume(pred_path)
    target_samples = list(samples.values())[:limit]
    pending = [s for s in target_samples if s.sample_id not in done]
    print(f"{METHOD}[finalize] completed: {len(done)} pending: {len(pending)}", flush=True)
    if not pending:
        return 0

    for s in pending:
        if s.sample_id not in plans:
            raise ValueError(f"Missing Stage 1 plan for {s.sample_id}")
        if not (round1_dir / f"{s.sample_id}.png").is_file():
            raise ValueError(f"Missing Stage 2 Round-1 image for {s.sample_id}")
        if max_iterations >= 2 and s.sample_id not in critiques:
            raise ValueError(f"Missing Stage 3 critique for {s.sample_id}")

    # Generate Round-2 images only for samples rejected by Critic.
    need_gen2 = [
        s.sample_id
        for s in pending
        if max_iterations >= 2
        and critiques[s.sample_id].get("previous_step_success") is False
        and not (round2_dir / f"{s.sample_id}.png").is_file()
    ]
    print(f"{METHOD}[finalize] round2 generations needed: {len(need_gen2)}", flush=True)
    failures = 0
    failed_ids: set[str] = set()
    if need_gen2:
        t2i = T2IEngine(cfg)

        def gen2_one(sid: str) -> str:
            prompt = critiques[sid]["refine_prompt"]
            out_path = round2_dir / f"{sid}.png"
            for i in range(cfg.sample_retries + 1):
                try:
                    t2i.generate(prompt, out_path, seed=cfg.seed + 1)
                    return sid
                except Exception:
                    if i == cfg.sample_retries:
                        raise
                    time.sleep(2**i)
            return sid

        with ThreadPoolExecutor(cfg.workers) as pool:
            futures = {pool.submit(gen2_one, sid): sid for sid in need_gen2}
            for future in tqdm(as_completed(futures), total=len(need_gen2), desc=f"{METHOD}[gen2]"):
                try:
                    future.result()
                except Exception as exc:
                    sid = futures[future]
                    failures += 1
                    failed_ids.add(sid)
                    _append_jsonl_row(
                        exp / f"errors_{METHOD}_gen2.jsonl",
                        {"sample_id": sid, "error": type(exc).__name__, "reason": str(exc)[:250]},
                    )

    t2i_name = "mock-t2i" if cfg.mock_media else cfg.t2i_model
    i2v_name = "mock-i2v" if cfg.mock_media else cfg.i2v_model

    with pred_path.open("a", encoding="utf8") as stream:
        for sample in pending:
            sid = sample.sample_id
            if sid in failed_ids:
                continue
            plan_row = plans[sid]
            crit_row = critiques.get(sid)
            step_prompts = [plan_row["original_prompt"]]
            critic_history: list[dict[str, Any]] = []
            critic_passed = False
            src_img = round1_dir / f"{sid}.png"
            total_tokens = int(plan_row.get("tokens", 0))
            total_latency = float(plan_row.get("latency_sec", 0.0))

            if crit_row is not None:
                critic_history.append(
                    {
                        "round": int(crit_row.get("round", 1)),
                        "prompt_evaluated": crit_row["prompt_evaluated"],
                        "previous_step_success": crit_row["previous_step_success"],
                        "refine_prompt": crit_row["refine_prompt"],
                        "raw_response": crit_row.get("raw_response", ""),
                    }
                )
                total_tokens += int(crit_row.get("tokens", 0))
                total_latency += float(crit_row.get("latency_sec", 0.0))
                if crit_row.get("previous_step_success") is True:
                    critic_passed = True
                elif crit_row.get("previous_step_success") is False:
                    step_prompts.append(crit_row["refine_prompt"])
                    src_img = round2_dir / f"{sid}.png"

            dest_img = images_dir / f"{sid}.png"
            shutil.copyfile(src_img, dest_img)
            image_path = dest_img.relative_to(exp.parent.parent).as_posix()

            planner_label = plan_row.get("planner_label") or (
                Path(planner_ckpt).name if planner_ckpt else "mock-interleavethinker-planner"
            )
            critic_label = (crit_row or {}).get("critic_label") or (
                Path(critic_ckpt).name if critic_ckpt else "mock-interleavethinker-critic"
            )
            gen_log = {
                "sample_id": sid,
                "method": METHOD,
                "planner_ckpt": planner_label,
                "critic_ckpt": critic_label,
                "max_iterations": max_iterations,
                "iterations_used": len(step_prompts),
                "internal_critic_passed": critic_passed,
                "user_prompt": plan_row["user_prompt"],
                "planner_raw": plan_row.get("planner_raw", ""),
                "execution_plan": plan_row.get("execution_plan", []),
                "step_prompts": step_prompts,
                "critic_history": critic_history,
                "final_route": "PLAN_GENERATE",
            }
            save_text(dest / "generation" / f"{sid}.json", json.dumps(gen_log, ensure_ascii=False, indent=2))

            row = InterleaveThinkerPredictionOutput(
                **sample.model_dump(include=set(Identity.model_fields)),
                language=sample.language,
                method=METHOD,
                output=Output(
                    text=plan_row["opinion_text"],
                    image_path=image_path,
                    image_source="generated",
                    video_path=None,
                    video_source="none",
                ),
                routing_telemetry=RoutingTelemetry(
                    image_initial_route="PLAN_GENERATE",
                    image_final_route="PLAN_GENERATE",
                    video_final_route="NONE",
                    visual_relation=None,
                    selected_kb_image_id=None,
                    selected_kb_video_id=None,
                    fallback_triggered=False,
                    fallback_reason=None,
                    reflection_rounds=len(critic_history),
                    internal_critic_passed=critic_passed,
                    leakage_check_passed=True,
                ),
                trace=InterleaveThinkerTrace(
                    chosen_aspect=sample.aspect_hint,
                    retrieved_text_ids=[],
                    retrieved_media_ids=[],
                    image_prompt=step_prompts[-1],
                    video_motion_prompt=None,
                    critic_history=[],
                    max_iterations=max_iterations,
                    iterations_used=len(step_prompts),
                    planner_ckpt=planner_label,
                    critic_ckpt=critic_label,
                    step_prompts=step_prompts,
                    interleave_critic_history=critic_history,
                ),
                runtime_meta=RuntimeMeta(
                    llm_model=planner_label,
                    vlm_critic_model=critic_label,
                    t2i_model=t2i_name,
                    i2v_model=i2v_name,
                    latency_sec=round(total_latency, 4),
                    total_tokens=total_tokens,
                ),
            )
            stream.write(row.model_dump_json() + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return failures


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def audit_interleave_thinker(
    data: Path,
    exp: Path,
    *,
    allow_incomplete: bool = False,
) -> dict[str, InterleaveThinkerPredictionOutput]:
    data = Path(data)
    exp = Path(exp)
    samples = unique(read_rows(data / "eval_dataset.jsonl", EvalSample))
    _require(bool(samples), "empty evaluation set")
    manifest_path = exp / f"manifest_{METHOD}.json"
    if manifest_path.exists():
        hashes = json.loads(manifest_path.read_text(encoding="utf8"))["sha256"]
        _require(
            hashlib.sha256((data / "eval_dataset.jsonl").read_bytes()).hexdigest()
            == hashes["eval_dataset.jsonl"],
            "Evaluation dataset changed",
        )
    rows = unique(read_rows(exp / f"predictions_{METHOD}.jsonl", InterleaveThinkerPredictionOutput))
    if allow_incomplete:
        _require(rows.keys() <= samples.keys(), "Unknown sample IDs")
    else:
        _require(rows.keys() == samples.keys(), f"Sample ID mismatch: {rows.keys() ^ samples.keys()}")
    for sid, row in rows.items():
        sample = samples[sid]
        _require(
            row.method == METHOD
            and all(getattr(row, k) == getattr(sample, k) for k in Identity.model_fields),
            f"{METHOD}/{sid}: identity mismatch",
        )
        _require(row.routing_telemetry.leakage_check_passed, f"{METHOD}/{sid}: isolation flag false")
        _require(
            not any(JUDGE_MODEL in str(v).lower() for v in row.runtime_meta.model_dump().values()),
            f"{METHOD}/{sid}: judge overlap",
        )
        _require(
            not row.trace.retrieved_text_ids and not row.trace.retrieved_media_ids,
            f"{METHOD}/{sid}: pure generation baseline invoked retrieval",
        )
        _require(
            row.output.image_source == "generated"
            and row.routing_telemetry.image_initial_route == "PLAN_GENERATE"
            and row.routing_telemetry.image_final_route == "PLAN_GENERATE"
            and row.routing_telemetry.selected_kb_image_id is None,
            f"{METHOD}/{sid}: invalid generation route/source",
        )
        image = safe_path(exp.parent.parent, row.output.image_path) if row.output.image_path else None
        _require(
            image is not None and image.suffix.lower() == ".png" and image.is_file(),
            f"{METHOD}/{sid}: missing generated PNG",
        )
        with Image.open(image) as png:
            _require(png.format == "PNG", f"{METHOD}/{sid}: invalid generated PNG")
            png.verify()
        gen_path = exp / METHOD / "generation" / f"{sid}.json"
        _require(gen_path.is_file(), f"{METHOD}/{sid}: missing generation log")
    return rows
