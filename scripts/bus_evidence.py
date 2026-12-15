"""Rerun first-stage retrieval on the two bus inputs. Never feed examples to the system."""

import base64
import json
import re
from html import escape

import yaml
from PIL import Image

from agents.parser import ConstraintQueryParser
from agents.strategist_router import eligible
from backends.llm_vlm import Chat
from config import ROOT, Config
from retriever.internal_kb import StrictIsolatedRetriever
from schemas.dataset_io import EvalSample, read_rows, safe_path
from scripts.build_bus_pilot import DATA, EXP, clean
from scripts.validate_outputs import require, validate


def compare(sample, kb, control, case):
    baseline = ConstraintQueryParser(Chat(kb.cfg)).run(sample, [])
    query = baseline.model_copy(
        update={"text_evidence_query": case["text"], "visual_intent_query": case["visual"]}
    )
    focused = kb.retrieve(sample, query, enable_web=False)
    require(focused.leakage_check_passed, "isolation")

    def matches(rows):
        return [r for r in rows if r.stance_by_proposition.get(sample.proposition) == sample.stance]

    original = [kb.texts[i] for i in control.trace.retrieved_text_ids]
    require(
        control.sample_id == sample.sample_id and control.method == "full_adaptive", "wrong baseline"
    )
    comments = []
    seen = set()
    for r in matches(focused.texts):
        norm = clean(r.text)
        if (
            r.record_id.startswith("C_")
            and re.search(case["evidence"], r.text)
            and norm not in seen
            and "@" not in r.text
        ):
            comments.append({"id": r.record_id, "excerpt": r.text[:90]})
            seen.add(norm)
    chosen = next(
        (
            r
            for r in eligible(focused.images, sample)
            if case["cue"] in r.visual_caption and "neutral" in r.tags and "STOP" not in r.visual_caption
        ),
        None,
    )
    require(comments and chosen, "No supporting evidence for this illustration")
    path = safe_path(kb.root, chosen.media_path)
    with Image.open(path) as img:
        img.verify()
    # Deliberately block both selected items, then re-run exactly the same search.
    blocked = sample.model_copy(deep=True)
    blocked.isolation_meta.blocked_record_ids.extend([comments[0]["id"], chosen.record_id])
    blocked.isolation_meta.blocked_image_ids.append(chosen.media_id)
    rerun = kb.retrieve(blocked, query)
    require(
        not {comments[0]["id"], chosen.record_id}.intersection(
            r.record_id for r in rerun.texts + rerun.media
        )
        and chosen.media_id not in {r.media_id for r in rerun.media},
        "blocked item survived",
    )

    def ids(rows):
        return [r.record_id for r in rows]

    result = dict(
        sample_id=sample.sample_id,
        stance=sample.stance,
        aspect=case["aspect"],
        baseline=dict(
            query=baseline.text_evidence_query, top5=ids(original), matched=ids(matches(original))
        ),
        focused=dict(
            query=case["text"],
            visual_query=case["visual"],
            top5=ids(focused.texts),
            matched=ids(matches(focused.texts)),
            media=[r.media_id for r in focused.images],
        ),
        comments=comments[:2],
        image=chosen.media_id,
        image_path=chosen.media_path,
        caption=chosen.visual_caption,
        explanation=case["reason"],
        illustrative_text=case["example"],
        exclusion_test={
            "removed_text": comments[0]["id"],
            "removed_image": chosen.media_id,
            "passed": True,
            "new_text_ids": ids(rerun.texts),
            "new_image_ids": [r.media_id for r in rerun.images],
        },
    )
    return result


HEAD = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>杭州公交 · 同一命题，两种立场</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f4ee;color:#193233;font:16px/1.7 system-ui,sans-serif}
main{width:min(1080px,92vw);margin:36px auto 60px}header{border-top:4px solid #183332;padding:16px 0}
h1{font-size:clamp(24px,4vw,38px);margin:6px 0 12px;line-height:1.33}h2{font-size:21px;margin:0 0 16px}
h3{font-size:15px;color:var(--color,#196155);margin:22px 0 8px}section{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:22px 0}
article{--color:#13665d;background:#fff;border:1px solid #d9ded8;border-top:5px solid var(--color);padding:22px;border-radius:8px;min-width:0}
article+article{--color:#9f4828}b{color:var(--color)}p{margin:5px 0 10px}small,code{font-size:13px;color:#506363;overflow-wrap:anywhere}
img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#f2f4f4}blockquote{margin:10px 0;border-left:3px solid var(--color);padding:0 0 0 15px}
aside{padding:14px 18px;background:#e3ece8;border-radius:5px}summary{cursor:pointer;color:#335b59}
details{margin-top:18px}footer{font-size:14px;color:#566566} @media(max-width:760px){section{grid-template-columns:1fr}article{padding:16px}}
</style><main><header><small>EAR-MAG　 /　单事件本地检索试跑　 /　杭州公交</small>
<h1>没乘客上下车，公交该不该越站？</h1>"""


def render(rows, s, counts):
    html = [
        HEAD,
        f"<p><strong>命题　</strong>{escape(s.proposition)}</p><p>{escape(s.background.summary)}</p></header>",
        f"<aside>同一背景、同一命题、同一个检索库。筛查后保留 {counts['text']} 条文本、{counts['images']} 张原图。"
        "下列两组检索均在本机完成。第二组检索词由助手设定，短评根据召回材料另写。试跑程序没有调用生成模型或视觉裁判。</aside><section>",
    ]
    for r in rows:
        color = "支持" if r["stance"] == "support" else "反对"
        img = base64.b64encode(
            safe_path(DATA / "internal_media_kb", r["image_path"]).read_bytes()
        ).decode()
        before, after = len(r["baseline"]["matched"]), len(r["focused"]["matched"])
        html.extend(
            [
                f"<article><h2><b>{color}</b>　{escape(r['aspect'])}</h2>",
                f'<img alt="{escape(r["caption"])}" src="data:image/jpeg;base64,{img}">',
                f"<h3>短评示例 · 助手另写</h3><p>{escape(r['illustrative_text'])}</p>",
                "<h3>检索到的原评论</h3>",
            ]
        )
        for comment in r["comments"]:
            html.append(
                f"<blockquote>{escape(comment['excerpt'])}<br><code>{comment['id']}</code></blockquote>"
            )
        html.extend(
            [
                f"<h3>配图依据</h3><p>{escape(r['explanation'])}</p><code>{r['image']}</code>",
                f"<h3>前五条中带同立场标注的记录</h3><p>命题原文　<b>{before}/5</b>　　人工检索词　<b>{after}/5</b></p>",
                f"<details><summary>查看检索词、候选与屏蔽复测</summary><p>文本　{escape(r['focused']['query'])}</p>"
                f"<p>画面　{escape(r['focused']['visual_query'])}</p><code>{' · '.join(r['focused']['top5'])}</code>"
                f"<p>追加屏蔽首条引文、选图和来源记录后重跑，三者均未再次召回。</p></details></article>",
            ]
        )
    html.append(
        "</section><footer>计数依据为清洗数据里作者针对本命题的立场标注。未标注不等于持相反立场。检索排序已使用已有立场提示，样本仅有一对，不能据此推算模型准确率。图片来自内部素材库，保留原图署名。</footer></main></html>"
    )
    (EXP / "杭州公交_正反立场对照.html").write_text("\n".join(html), encoding="utf8")


def main():
    cfg = Config.load(enable_video=False, enable_web_search=False, embedding_model=None)
    require(not cfg.embedding_model and cfg.mock_llm and cfg.mock_media, "Use offline configuration")
    cases = yaml.safe_load((ROOT / "configs/bus_pilot.yaml").read_text())
    kb = StrictIsolatedRetriever(DATA / "internal_media_kb", cfg)
    samples = list(read_rows(DATA / "eval_dataset.jsonl", EvalSample))
    control = validate(DATA, EXP, "full_adaptive")
    rows = [compare(s, kb, control[s.sample_id], cases[s.stance]) for s in samples]
    counts = json.loads((DATA / "dedup.json").read_text())["counts"]
    (EXP / "evidence.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    render(rows, samples[0], counts)
    for r in rows:
        print(
            r["stance"],
            len(r["baseline"]["matched"]),
            len(r["focused"]["matched"]),
            r["image"],
            r["comments"],
        )


if __name__ == "__main__":
    main()
