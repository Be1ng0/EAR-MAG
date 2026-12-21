"""Method-blind dual visual evaluation: Event Specificity (0-3) & Event Consistency (0-3).

Strictly hides method name, target stance, opinion text, prompt, and image source.
Deduplicates identical (sample_id, image_sha256) pairs so shared retrieved images
receive identical ratings with zero inter-method variance.
"""

import argparse
import hashlib
import json
import random
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import Field

from backends.llm_vlm import Chat
from config import ROOT, Config
from schemas.dataset_io import EvalSample, Nonempty, Strict, read_rows, safe_path

ALL9_METHODS = (
    "full_adaptive",
    "always_generate",
    "zero_shot",
    "pure_retrieval",
    "eaig_adapted",
    "newsimages_adapted",
    "caption_rag",
    "rule_based_hybrid",
    "llm_i_adapted",
)

ConsistencyIssue = Literal[
    "factual_contradiction",
    "fabricated_detail",
    "context_or_region_mismatch",
    "language_mismatch",
    "watermark_or_screenshot_clutter",
    "gibberish_or_artifact",
    "off_topic_or_wrong_event",
]


class DualEventRating(Strict):
    observed_elements: Nonempty
    specificity_score: int = Field(ge=0, le=3)
    specificity_reason: Nonempty
    consistency_score: int = Field(ge=0, le=3)
    consistency_issues: list[ConsistencyIssue] = Field(default_factory=list)
    consistency_reason: Nonempty


PROMPT_TEMPLATE = """你是严格、客观的多模态视觉评测裁判。你将看到一个真实社会事件的背景信息 B、一个意见命题 p、事件目标语言，以及一张待测图片 I（不提供方法名、不提供立场、不提供正文评论）。
请**先客观描述图中直接可见的元素，再严格按照两套独立量表打分**，不要脑补图中不存在的细节。

【指标一：配图事件特异性 specificity_score（0~3 整数）】
衡量：只看图中直接可见的视觉线索，图片能在多大程度上具体指向本事件与命题核心机制（专门识别“换到同领域任意新闻都能用的通用图”）。
- 0 分（无关/错位）：画面与本事件无关、明显指向其他事件，或画面严重模糊/畸变/纯杂乱文字截图导致无法辨认有效事件视觉信息。
- 1 分（仅通用大类）：只呈现宽泛大类题材（如普通城市公交外景、普通办公室/人群/街头/抽象概念），看不出本命题的具体争议机制，也看不出是哪一件具体事件。
- 2 分（体现命题机制）：清楚展示本命题涉及的具体争议机制、关键动作、设施或因果对比（例如按车内下车铃、入门阶梯被抽走、高龄求职者被高额门槛拦在门外、无门槛递碗热面），但仅凭画面仍难以唯一区分具体事件/地域/主体。
- 3 分（机制 + 可核验事件专属细节）：同时呈现与命题相符的具体机制或核心现场，且包含能直接对照事件背景 B 核验的本事件专属可见特征（如与背景吻合的特定机构/法案/产品/车型/地域环境/真实事件主体或可信现场标识）。
防作弊硬规则：
1. 不能仅因照片看起来写实就推定地点或来源；
2. 仅在通用背景上生硬贴一句命题标题/口号，不能替代可见机制，不得判 2 或 3 分；
3. 凭空编造背景未提及的站名、数据或牌匾，不得判 3 分（且须在一致性中扣分）。

【指标二：配图事件一致性 consistency_score（0~3 整数）】
以 B 为事实依据，命题是待讨论的观点，不能直接当作事实。只评画面可见的主体、场景、行为、事实和文字。通用但兼容的画面可得3分，缺少辨识度只影响特异性；不能以文案、语言、外貌推断国籍或地点。合理示意、抽象隐喻不当作真实现场或已发生结果。只在虚构具体事实或造成误导时扣分。
- 0 严重事实矛盾、明确指向错误事件或严重误导性虚构。
- 1 主体、场景、行为或文字存在明显事实偏差，如把未证实的数字或政策画成既定事实。
- 2 基本符合，仅有轻微非核心事实偏差，须指出具体偏差。
- 3 可见信息符合事件，无可识别事实冲突或误导。
水印、乱码、审美、畸变及语种差异只记录标签，除非影响事实表达，否则不扣一致性分。抽象政策、科研事件可用可核验的特有对象和关系体现事件专属细节，无须真实现场。评分理由须给出图中依据。

【一致性问题标签 consistency_issues】（无问题填 []；有问题则从以下枚举中多选）：
- "factual_contradiction": 与背景事实矛盾
- "fabricated_detail": 编造背景未提及的具体数字/日期/标语/条款
- "context_or_region_mismatch": 地域/文化/人物/制度语境明显错位
- "language_mismatch": 图内可读文字语言与事件目标语言冲突
- "watermark_or_screenshot_clutter": 明显水印、二维码、广告或杂乱聊天/网页截图
- "gibberish_or_artifact": 明显乱码错字或 AI 肢体/结构畸变
- "off_topic_or_wrong_event": 跑题或指向其他事件

严格输出 JSON（不要 markdown 代码块或额外说明）：
{
  "observed_elements": "1~2句客观描述图中直接可见的主体、场景、动作与文字",
  "specificity_score": 0,
  "specificity_reason": "1句判定依据",
  "consistency_score": 0,
  "consistency_issues": [],
  "consistency_reason": "1句判定依据"
}

待测事件与命题信息：
"""


def select_stratified_samples(
    samples: list[EvalSample], sample_per_event: int = 1
) -> list[EvalSample]:
    if sample_per_event <= 0:
        return list(samples)
    by_event: dict[str, list[EvalSample]] = defaultdict(list)
    for s in samples:
        by_event[s.event_id].append(s)
    picked: list[EvalSample] = []
    want = "support"
    for eid in sorted(by_event):
        group = by_event[eid]
        chosen: list[EvalSample] = []
        for _ in range(min(sample_per_event, len(group))):
            candidate = next(
                (r for r in group if r.stance == want and r not in chosen),
                next(r for r in group if r not in chosen),
            )
            chosen.append(candidate)
            want = "oppose" if candidate.stance == "support" else "support"
        picked.extend(chosen)
    return picked


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_prompt(sample: EvalSample) -> str:
    payload = {
        "event_language": "中文 (zh)" if sample.language == "zh" else "English (en)",
        "event_summary": sample.background.summary,
        "known_facts": sample.background.known_facts,
        "proposition": sample.proposition,
    }
    return PROMPT_TEMPLATE + json.dumps(payload, ensure_ascii=False, indent=2)


def load_cache(cache_path: Path) -> dict[str, dict]:
    cached: dict[str, dict] = {}
    if not cache_path.is_file():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cached[row["cache_key"]] = row
    return cached


def rate_image(
    cfg: Config,
    sample: EvalSample,
    image_path: Path,
    judge_model: str,
    image_max_side: int = 768,
) -> DualEventRating:
    if cfg.mock_llm:
        return DualEventRating(
            observed_elements="Mock visual inspection of the supplied image.",
            specificity_score=2,
            specificity_reason="Offline mock rating.",
            consistency_score=2,
            consistency_issues=[],
            consistency_reason="Offline mock rating.",
        )
    chat = Chat(cfg)
    try:
        return chat.ask(
            build_prompt(sample),
            DualEventRating,
            image=image_path,
            judge_model=judge_model,
            image_max_side=image_max_side,
        )
    finally:
        chat.close()


def summarize(records_by_method: dict[str, list[dict]], methods: list[str]) -> dict:
    summary = {}
    for m in methods:
        rows = records_by_method.get(m, [])
        rated = [r for r in rows if r["status"] == "rated"]
        n_total = len(rows)
        n_rated = len(rated)
        if not n_rated:
            summary[m] = {"n_total": n_total, "n_rated": 0}
            continue
        specs = [r["rating"]["specificity_score"] for r in rated]
        conss = [r["rating"]["consistency_score"] for r in rated]
        spec_ge2 = sum(s >= 2 for s in specs)
        spec_3 = sum(s == 3 for s in specs)
        cons_ge2 = sum(c >= 2 for c in conss)
        cons_3 = sum(c == 3 for c in conss)
        risk = sum(c <= 1 for c in conss)
        dual_pass = sum(s >= 2 and c >= 2 for s, c in zip(specs, conss, strict=True))
        strict_gold = sum(s == 3 and c == 3 for s, c in zip(specs, conss, strict=True))
        issues = Counter(
            issue
            for r in rated
            for issue in r["rating"].get("consistency_issues", [])
        )
        by_source: dict[str, list[dict]] = defaultdict(list)
        for r in rated:
            by_source[r.get("image_source", "unknown")].append(r)
        source_breakdown = {}
        for src, srows in sorted(by_source.items()):
            ss = [r["rating"]["specificity_score"] for r in srows]
            cs = [r["rating"]["consistency_score"] for r in srows]
            dp = sum(a >= 2 and b >= 2 for a, b in zip(ss, cs, strict=True))
            source_breakdown[src] = {
                "n": len(srows),
                "spec_mean": round(sum(ss) / len(ss), 3),
                "cons_mean": round(sum(cs) / len(cs), 3),
                "dual_pass_pct": round(100.0 * dp / len(srows), 1),
            }
        summary[m] = {
            "n_total": n_total,
            "n_rated": n_rated,
            "spec_mean": round(sum(specs) / n_rated, 3),
            "spec_ge2_pct": round(100.0 * spec_ge2 / n_rated, 1),
            "spec_3_pct": round(100.0 * spec_3 / n_rated, 1),
            "spec_dist": {str(k): specs.count(k) for k in range(4)},
            "cons_mean": round(sum(conss) / n_rated, 3),
            "cons_ge2_pct": round(100.0 * cons_ge2 / n_rated, 1),
            "cons_3_pct": round(100.0 * cons_3 / n_rated, 1),
            "cons_risk_pct": round(100.0 * risk / n_rated, 1),
            "cons_dist": {str(k): conss.count(k) for k in range(4)},
            "dual_pass_pct": round(100.0 * dual_pass / n_rated, 1),
            "strict_gold_pct": round(100.0 * strict_gold / n_rated, 1),
            "top_issues": dict(issues.most_common()),
            "by_source": source_breakdown,
        }
    return summary


def format_markdown(
    summary: dict,
    methods: list[str],
    *,
    judge_model: str,
    n_samples: int,
    n_events: int,
    n_unique_images: int,
) -> str:
    ranked = sorted(
        methods,
        key=lambda m: (
            summary[m].get("dual_pass_pct", -1),
            summary[m].get("cons_mean", -1) + summary[m].get("spec_mean", -1),
        ),
        reverse=True,
    )
    lines = [
        "# 配图「事件特异性 + 事件一致性」盲测评测报告",
        "",
        f"- **独立视觉裁判**：`{judge_model}`（完全独立于生成与路由模型，隐藏方法名、立场、正文与来源）",
        f"- **评测样本**：{n_events} 个事件、{n_samples} 条任务 × {len(methods)} 种方法（去重后独立图片 {n_unique_images} 张）",
        "- **核心指标**：",
        "  - **事件特异性（Event Specificity, 0–3 ↑）**：0 无关 / 1 通用大类 / 2 命题机制 / 3 机制 + 可核验事件专属细节",
        "  - **事件一致性（Event Consistency, 0–3 ↑）**：0 冲突幻觉 / 1 明显事实偏差 / 2 基本一致 / 3 严格一致零越界",
        "  - **双达标率（Dual-Pass ↑）**：同时满足 `Spec ≥ 2`（非通用图）且 `Cons ≥ 2`（无明显事实偏差）的比例",
        "",
        "## 各方法主表（按双达标率降序）",
        "",
        "| 方法 | 有效图 | 事件特异性 ↑ (0–3) | 非通用率 Spec≥2 ↑ | 事件一致性 ↑ (0–3) | 一致性达标 Cons≥2 ↑ | 双达标率 ↑ (Spec≥2 & Cons≥2) | 严格双满分率 ↑ (Spec=3 & Cons=3) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in ranked:
        s = summary[m]
        if not s.get("n_rated"):
            continue
        bold = "**" if m == "full_adaptive" else ""
        lines.append(
            f"| {bold}{m}{bold} | {s['n_rated']}/{s['n_total']} | "
            f"{bold}{s['spec_mean']:.2f}{bold} | {s['spec_ge2_pct']:.1f}% | "
            f"{bold}{s['cons_mean']:.2f}{bold} | {s['cons_ge2_pct']:.1f}% | "
            f"{bold}{s['dual_pass_pct']:.1f}%{bold} | {s['strict_gold_pct']:.1f}% |"
        )
    lines += ["", "## 一致性问题分布（命中次数）", ""]
    lines.append("| 方法 | 地域/语境错位 | 事实编造 | 水印/杂乱截图 | 乱码/畸变 | 语种冲突 | 跑题/错事件 | 事实矛盾 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in ranked:
        iss = summary[m].get("top_issues", {})
        lines.append(
            f"| {m} | {iss.get('context_or_region_mismatch', 0)} | "
            f"{iss.get('fabricated_detail', 0)} | "
            f"{iss.get('watermark_or_screenshot_clutter', 0)} | "
            f"{iss.get('gibberish_or_artifact', 0)} | "
            f"{iss.get('language_mismatch', 0)} | "
            f"{iss.get('off_topic_or_wrong_event', 0)} | "
            f"{iss.get('factual_contradiction', 0)} |"
        )
    return "\n".join(lines) + "\n"


def run_eval(
    *,
    data_dir: Path,
    exp_dir: Path,
    methods: list[str],
    cfg: Config,
    judge_model: str,
    out_dir: Path,
    sample_per_event: int = 1,
    sample_ids: list[str] | None = None,
    workers: int = 4,
    image_max_side: int = 768,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_samples = list(read_rows(data_dir / "eval_dataset.jsonl", EvalSample))
    if sample_ids:
        want_set = set(sample_ids)
        selected = [s for s in all_samples if s.sample_id in want_set]
    else:
        selected = select_stratified_samples(all_samples, sample_per_event=sample_per_event)

    # Collect method entries & deduplicate by (sample_id, image_sha256)
    method_entries: dict[str, list[dict]] = {m: [] for m in methods}
    unique_jobs: dict[str, tuple[EvalSample, Path]] = {}

    for m in methods:
        pred_file = exp_dir / f"predictions_{m}.jsonl"
        if not pred_file.is_file():
            raise FileNotFoundError(f"Missing predictions file: {pred_file}")
        preds = {
            row["sample_id"]: row
            for line in pred_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for row in [json.loads(line)]
        }
        for s in selected:
            row = preds.get(s.sample_id)
            if not row or not row.get("output", {}).get("image_path"):
                method_entries[m].append(
                    {"sample_id": s.sample_id, "event_id": s.event_id, "status": "missing"}
                )
                continue
            img_path = safe_path(ROOT, row["output"]["image_path"])
            if not img_path.is_file():
                method_entries[m].append(
                    {"sample_id": s.sample_id, "event_id": s.event_id, "status": "missing_file"}
                )
                continue
            sha = file_sha256(img_path)
            protocol = f"v2|{cfg.mock_llm}|{judge_model}|{image_max_side}|{build_prompt(s)}"
            ckey = f"{s.sample_id}::{sha}::{hashlib.sha256(protocol.encode()).hexdigest()}"
            unique_jobs.setdefault(ckey, (s, img_path))
            method_entries[m].append(
                {
                    "sample_id": s.sample_id,
                    "event_id": s.event_id,
                    "language": s.language,
                    "stance": s.stance,
                    "image_path": row["output"]["image_path"],
                    "image_source": row["output"].get("image_source", "unknown"),
                    "visual_decision": row.get("routing_telemetry", {}).get("visual_decision"),
                    "cache_key": ckey,
                    "status": "pending",
                }
            )

    cache_path = out_dir / "ratings_cache.jsonl"
    cached = load_cache(cache_path)
    todo = [(k, v[0], v[1]) for k, v in unique_jobs.items() if k not in cached]
    rng = random.Random(42)
    rng.shuffle(todo)

    print(
        f"Evaluating {len(selected)} tasks x {len(methods)} methods "
        f"({len(unique_jobs)} unique images, {len(cached)} cached, {len(todo)} to score) "
        f"with judge={judge_model}",
        flush=True,
    )

    write_lock = threading.Lock()
    done_count = 0
    errors = []

    def worker_fn(ckey: str, sample: EvalSample, img_path: Path):
        rating = rate_image(cfg, sample, img_path, judge_model, image_max_side=image_max_side)
        record = {
            "cache_key": ckey,
            "sample_id": sample.sample_id,
            "event_id": sample.event_id,
            "judge_model": judge_model,
            "rating": rating.model_dump(),
        }
        with write_lock:
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
        return ckey, record

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = {pool.submit(worker_fn, k, s, p): (k, s.sample_id) for k, s, p in todo}
            for fut in as_completed(futs):
                ckey, sid = futs[fut]
                try:
                    k, rec = fut.result()
                    cached[k] = rec
                    done_count += 1
                    if done_count % 15 == 0 or done_count == len(todo):
                        print(f"Progress: {done_count}/{len(todo)} unique images rated", flush=True)
                except Exception as exc:
                    errors.append({"cache_key": ckey, "sample_id": sid, "error": str(exc)})
                    print(f"ERROR rating {sid}: {exc}", flush=True)

    # Assemble per-method full records
    records_by_method: dict[str, list[dict]] = {}
    for m, entries in method_entries.items():
        assembled = []
        for e in entries:
            if e["status"] == "pending":
                hit = cached.get(e["cache_key"])
                if hit:
                    e = {**e, "status": "rated", "rating": hit["rating"]}
                else:
                    e = {**e, "status": "error"}
            assembled.append(e)
        records_by_method[m] = assembled

    n_events = len({s.event_id for s in selected})
    summary = summarize(records_by_method, methods)
    md = format_markdown(
        summary,
        methods,
        judge_model=judge_model,
        n_samples=len(selected),
        n_events=n_events,
        n_unique_images=len(unique_jobs),
    )

    report = {
        "judge_model": judge_model,
        "rubric": PROMPT_TEMPLATE,
        "mock": cfg.mock_llm,
        "image_max_side": image_max_side,
        "data_dir": str(data_dir),
        "exp_dir": str(exp_dir),
        "n_events": n_events,
        "n_samples": len(selected),
        "sample_ids": [s.sample_id for s in selected],
        "n_unique_images": len(unique_jobs),
        "errors": errors,
        "summary": summary,
        "records": records_by_method,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/openlux.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "data/paper_20261215_kb")
    parser.add_argument("--exp_name", default="paper_image_live")
    parser.add_argument("--methods", nargs="+", default=list(ALL9_METHODS))
    parser.add_argument("--judge", default="gpt-6.1-sol")
    parser.add_argument("--sample_per_event", type=int, default=1)
    parser.add_argument("--sample_ids", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--image_max_side", type=int, default=768)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    cfg = Config.load(args.config, mock_llm=True) if args.mock else Config.load(args.config)
    exp_dir = ROOT / "outputs" / args.exp_name
    out_dir = args.out or (exp_dir / f"event_v2_{args.judge.replace('/', '_')}_n{args.sample_per_event}")
    report = run_eval(
        data_dir=args.data,
        exp_dir=exp_dir,
        methods=args.methods,
        cfg=cfg,
        judge_model=args.judge,
        out_dir=out_dir,
        sample_per_event=args.sample_per_event,
        sample_ids=args.sample_ids,
        workers=args.workers,
        image_max_side=args.image_max_side,
    )
    print("\n" + (out_dir / "summary.md").read_text(encoding="utf-8"))
    if report["errors"]:
        print(f"WARNING: {len(report['errors'])} errors occurred; rerun to retry cached misses.")


if __name__ == "__main__":
    main()
