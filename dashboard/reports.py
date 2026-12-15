"""Read studio and CLI experiments without replaying model requests."""

import base64
import csv
import io
import json
import mimetypes
from html import escape

from config import ROOT
from dashboard.engine import LABELS, MODES_ZH, OUTPUT, checkpoint, load
from schemas.dataset_io import read_rows, safe_path
from schemas.prediction_io import MODES, PredictionOutput


def history():
    if not OUTPUT.exists():
        return []
    return sorted(
        (
            p
            for p in OUTPUT.iterdir()
            if not p.is_symlink()
            and p.is_dir()
            and ((p / "experiment.json").exists() or any(p.glob("predictions_*.jsonl")))
        ),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )


def results(exp):
    return [
        r
        for mode in MODES
        if (path := exp / f"predictions_{mode}.jsonl").is_file()
        for r in read_rows(path, PredictionOutput)
    ]


def artifact(exp, relative):
    if not relative:
        return None
    path = safe_path(ROOT, relative)
    if not path.is_relative_to(exp.resolve()) or path.suffix.lower() not in {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".mp4",
    }:
        raise ValueError("非法媒体路径")
    return path if path.is_file() else None


def past_debug(exp, row):
    # The original VS Code capture is stored separately from its prediction.
    path = exp.parent / "bus_agent_debug/live.json"
    if exp.name != "vscode_live_agent_capture" or not path.exists():
        return []
    trace = load(path)
    if exp.name not in trace.get("args", []):
        return []
    records = trace["events"]
    if not any(e["line"] == 68 and e["values"].get("sample") == row.sample_id for e in records):
        return []
    calls = []
    rankings = []
    events = []
    for event in records:
        v = event["values"]
        match event["line"]:
            case 79:
                req = v
            case 86:
                calls.append({**req, "raw": v["raw"], "tokens": v["used"]})
            case 60:
                rankings.append(
                    dict(
                        size=v["size"],
                        query=v["query"],
                        hits=[dict(id=v["ids"][i], score=v["scores"][i]) for i in v["order"]],
                    )
                )
            case 69 | 72 | 78 | 148 | 92:
                name = {69: "parse", 72: "retrieve", 78: "route", 148: "write", 92: "review"}[
                    event["line"]
                ]
                if not events or events[-1]["name"] != name:
                    events.append(
                        dict(
                            name=name,
                            output=v["text"] if name == "write" else v,
                            calls=calls,
                            rankings=rankings,
                        )
                    )
                    calls, rankings = [], []
    return events


def review(row):
    return next((r for r in row.trace.critic_history if r.selected), None)


def measurements(r):
    c = review(r)
    return [
        r.sample_id,
        MODES_ZH[r.method],
        r.output.image_source,
        c.blind_text_stance if c else "未审",
        c.factual_score if c else None,
        c.coord_score if c else None,
        c.action if c else "未审",
        r.runtime_meta.total_tokens,
        r.runtime_meta.latency_sec,
    ]


COLUMNS = ["样本", "模式", "配图", "文本立场", "事实一致性", "图文配合度", "审核动作", "Tokens", "秒"]


def table_csv(rows):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow(measurements(row))
    return out.getvalue().encode("utf-8-sig")


def report(exp, rows):
    parts = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
    <title>EAR-MAG · 实验报告</title><style>
    body{font:16px/1.75 system-ui;color:#133638;background:#f3f6f5;max-width:940px;margin:30px auto;padding:0 4%}
    article{border-radius:14px;background:white;padding:22px;margin:16px auto;border-top:4px solid #0b7466}
    img{max-height:380px;max-width:100%}summary{cursor:pointer;color:#006757}pre{white-space:pre-wrap;overflow-wrap:anywhere}
    small{color:#4a6a68}h2{font-size:20px}</style><h1>EAR-MAG · 图文实验报告</h1>""",
        "<small>"
        + escape(exp.name)
        + "　仅供内部核对。模拟结果不用于评价生成质量，未审模式没有分数。</small>",
    ]
    for row in rows:
        p = artifact(exp, row.output.image_path)
        caption = "支持" if row.stance == "support" else "反对"
        parts.append(
            f"<article><h2>{MODES_ZH[row.method]} · {caption}</h2><p>{escape(row.proposition)}</p>"
        )
        if p:
            parts.append(
                f'<img alt="配图" src="data:{mimetypes.guess_type(p.name)[0]};base64,{base64.b64encode(p.read_bytes()).decode()}">'
            )
        parts.append(
            f"<p>{escape(row.output.text)}</p><small>{escape(row.runtime_meta.llm_model)} · {row.runtime_meta.total_tokens} tokens · {row.runtime_meta.latency_sec} s</small>"
        )
        if c := review(row):
            parts.append(
                f"<p>事实一致性 {c.factual_score}/5　图文配合 {c.coord_score}/5　{c.action}</p>"
            )
        parts.append(
            f"<details><summary>查看输出记录</summary><pre>{escape(row.model_dump_json(indent=2))}</pre></details>"
        )
        for ev in checkpoint(exp, row.method)["events"] or past_debug(exp, row):
            parts.append(
                f"<details><summary>{LABELS[ev['name']]}</summary><pre>{escape(json.dumps(ev, ensure_ascii=False, indent=2))}</pre></details>"
            )
        parts.append("</article>")
    return "".join(parts) + "</html>"
