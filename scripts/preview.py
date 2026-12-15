"""Build an offline inspection page, never included in the evaluator's public set."""

import argparse
from html import escape
from pathlib import Path
from urllib.parse import quote

from config import ROOT
from schemas.dataset_io import EvalSample, read_rows
from schemas.prediction_io import MODES
from scripts.run_batch import experiment
from scripts.validate_outputs import validate

TITLE = {
    "zero_shot": "零样本直出",
    "pure_retrieval": "纯检索",
    "always_generate": "始终生成",
    "full_adaptive": "自适应",
}
SOURCE = {"generated": "生成图", "retrieved": "检索复用", "none": "无", "i2v_generated": "图生视频"}
HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EAR-MAG · 四模式结果核对</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f4;color:#183232;font:16px/1.65 system-ui,sans-serif}
main{max-width:1280px;margin:auto;padding:36px 4vw 80px}h1{font-size:clamp(25px,4vw,38px);letter-spacing:-1px;margin:4px 0}
aside{padding:14px 18px;background:#fff2d8;color:#75420e;border-left:4px solid #e89528;margin:18px 0 30px}
small,code{color:#37655c;font-size:13px}summary{cursor:pointer;padding:16px 0;font-weight:600}
details{border-top:1px solid #bfcfca}details[open]{padding-bottom:22px}summary span{color:#086251;margin-right:12px}
section{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}article{border:1px solid #d2dfdb;background:white;padding:15px;border-radius:10px;overflow-wrap:anywhere}
h2{margin:0;font-size:19px}p{font-size:15px;margin:10px 0 18px}img,video{display:block;background:#e9efed;width:100%;aspect-ratio:16/10;object-fit:contain;border-radius:5px;margin:10px 0}
article:last-child{border-top:3px solid #167e6c}a{color:#086251}footer{margin-top:22px}
@media(max-width:980px){section{grid-template-columns:1fr 1fr}}@media(max-width:580px){section{grid-template-columns:1fr}}
</style><main><small>EAR-MAG　/　工程验收</small><h1>四种模式的图文与视频</h1>"""


def card(row):
    o, t = row.output, row.routing_telemetry
    out = f"<article><h2>{TITLE[row.method]}</h2><code>{row.method}</code>"
    if o.image_path:
        path = quote(o.image_path)
        out += f'<a href="../../{path}"><img loading="lazy" src="../../{path}" alt="查看配图原件"></a>'
    out += f"<small>图片 · {SOURCE[o.image_source]}　视频 · {SOURCE[o.video_source]}</small><p>{escape(o.text)}</p>"
    if o.video_path:
        out += f'<video controls preload="none" playsinline src="../../{quote(o.video_path)}"></video>'
    review = f"盲审 {t.reflection_rounds} 轮" if t.reflection_rounds else "基线不盲审"
    return (
        out
        + f"<small>{review}　候选媒体 {len(row.trace.retrieved_media_ids)} 项<br>{t.image_final_route}</small></article>"
    )


def preview(data, exp):
    results = {mode: validate(data, exp, mode) for mode in MODES}
    entries = [row for batch in results.values() for row in batch.values()]
    offline = any(
        any(str(v).startswith("mock-") for v in row.runtime_meta.model_dump().values())
        for row in entries
    )
    parts = [
        HEADER,
        f"<div>{len(entries) // 4} 条任务　·　{len(entries)} 条预测　·　结构、隔离和媒体检查通过</div>",
    ]
    if offline:
        parts.append(
            "<aside>离线演示使用模拟模型。带 MOCK 的图片和短片是占位文件。文案、路由与盲审分数仅用于测试程序，请勿用于论文效果比较。</aside>"
        )
    for n, s in enumerate(read_rows(data / "eval_dataset.jsonl", EvalSample), 1):
        stance = "支持" if s.stance == "support" else "反对"
        parts.append(
            f"<details {'open' if n == 1 else ''}><summary><span>{n:02}　{stance}</span>{escape(s.proposition)}</summary>"
            f"<small>{escape(s.sample_id)}</small><p>{escape(s.background.summary)}</p><section>"
        )
        parts.extend(card(results[m][s.sample_id]) for m in MODES)
        parts.append("</section></details>")
    parts.append(
        "<footer>点击题目展开不同样本，点击图片查看原件。页面仅供内部核对，包含目标立场和方法名。</footer></main></html>"
    )
    (exp / "index.html").write_text("\n".join(parts), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/mock")
    ap.add_argument("--exp_name", default="demo")
    args = ap.parse_args()
    preview(args.data, experiment(args.exp_name))
