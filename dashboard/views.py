import base64
from html import escape
from pathlib import Path

import streamlit as st

from dashboard.engine import LABELS, MODES_ZH, checkpoint
from dashboard.reports import artifact, past_debug, review
from schemas.dataset_io import safe_path

STANCE = {
    "support": "支持",
    "oppose": "反对",
    "neutral": "中立",
    "unclear": "不明确",
    "irrelevant": "无关",
}
SOURCE = {"retrieved": "检索原图", "generated": "模型生成", "none": "无配图"}
STATUS = {
    "ready": "待执行",
    "running": "运行中",
    "paused": "已暂停",
    "done": "已完成",
    "failed": "运行失败",
}


def theme():
    st.html("<style>" + Path(__file__).with_name("style.css").read_text() + "</style>")


def icon(name):
    encoded = base64.b64encode(Path(__file__).with_name(name + ".svg").read_bytes()).decode()
    return "data:image/svg+xml;base64," + encoded


def brand():
    st.html(
        f'''<div class="brand"><img alt="" src="{icon("mark")}"><div><strong>EAR-MAG</strong><small>多智能体实验室</small></div></div>'''
    )


def heading(page, live):
    badge = "charge" if live else ""
    st.html(
        f'<div class="mast"><div><small>EAR-MAG　 /　 图文观点生成</small><h1>{escape(page)}</h1></div>'
        f'<span class="badge {badge}">●　新任务 · {"OpenLux" if live else "离线模拟"}</span></div>'
    )


def task(s, label):
    st.html(f'''<div class="tile"><small>{escape(label)}　 /　{STANCE[s.stance]}　 /　{escape(s.language.upper())}</small>
    <h2>{escape(s.proposition)}</h2><p>{escape(s.background.summary)}</p>
    <img alt="" src="{icon("orbit")}"></div>''')


def flow(names, complete=0):
    cells = []
    for i, name in enumerate(names):
        state = "done" if i < complete else "active" if i == complete else ""
        number = "✓" if i < complete else f"{i + 1:02}"
        cells.append(f'<div class="phase {state}"><span>{number}</span>{LABELS[name]}</div>')
    st.html('<div class="flow">' + "".join(cells) + "</div>")


def show_result(exp, row, compact=False):
    o = row.output
    mock = row.runtime_meta.llm_model.startswith("mock-")
    st.caption(
        f"{MODES_ZH[row.method]}　·　{STANCE[row.stance]}　·　{'离线模拟' if mock else '真实模型'}"
    )
    p = artifact(exp, o.image_path)
    left, right = (st.container(), st.container()) if compact else st.columns([1, 1.35])
    with left:
        if p:
            st.image(p.read_bytes(), width="stretch")
        st.caption("模拟占位图" if mock and o.image_source == "generated" else SOURCE[o.image_source])
        if video := artifact(exp, o.video_path):
            st.video(video.read_bytes())
    with right:
        st.text(o.text)
        if c := review(row):
            st.caption(
                f"文本{STANCE[c.blind_text_stance]} · 配图{STANCE[c.blind_media_stance]} · 事实 {c.factual_score}/5 · 协调 {c.coord_score}/5"
            )
            st.caption(
                f"第 {c.round} 轮入选　·　"
                + ("审核通过" if row.routing_telemetry.internal_critic_passed else "审核未通过")
            )
        else:
            st.caption("该基线不执行盲审")
        st.caption(f"{row.runtime_meta.total_tokens:,} tokens　·　{row.runtime_meta.latency_sec:.2f} 秒")


def candidates(data, value, rankings):
    for i, key in enumerate(["texts", "images"]):
        rows = value.get(key, [])
        if not rows:
            continue
        ranking = next(
            (
                r
                for r in rankings
                if r["hits"] and r["hits"][0]["id"] == rows[0].get("media_id" if i else "record_id")
            ),
            None,
        )
        if ranking:
            st.caption(f"从 {ranking['size']} 项中返回 {len(rows)} 项 · " + ranking["query"])
        for j, r in enumerate(rows):
            score = f"{ranking['hits'][j]['score']:.3f}" if ranking else "—"
            title = f"{j + 1:02}　{score}　" + r.get("media_id", r["record_id"])
            if i:
                with st.expander(title):
                    if data:
                        p = safe_path(data / "internal_media_kb", r["media_path"])
                        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                            st.image(p.read_bytes(), width=320)
                    st.text(r["visual_caption"])
                    if r.get("ocr_text"):
                        st.text(r["ocr_text"])
            else:
                st.caption(title)
                st.text(r["text"])


def event_view(exp, mode, ev, data):
    name = ev["name"]
    v = ev["output"]
    if name == "retrieve":
        candidates(data, v, ev.get("rankings", []))
    elif name == "parse":
        st.write("**文本查询**")
        st.text(v["text_evidence_query"])
        st.write("**图片查询**")
        st.text(v["visual_intent_query"])
        if ev.get("calls"):
            import json

            try:
                raw = json.loads(ev["calls"][-1]["raw"])["atomic_facts"]
                if raw != v["atomic_facts"]:
                    st.warning(
                        f"过滤前 {len(raw)} 条事实，过滤后 {len(v['atomic_facts'])} 条。请核对原始返回和结构化结果。"
                    )
            except (KeyError, ValueError, TypeError):
                pass
    elif name == "route":
        st.write("**直接选图**" if v["image_route"] == "RETRIEVE_DISPLAY" else "**规划生图**")
        st.text(v["chosen_aspect"])
        st.text(
            v["route_reason"]
            if v["route_reason"] != "offline fixture"
            else "离线规则选择，仅用于覆盖分支。"
        )
        if v["selected_media_id"]:
            st.code(v["selected_media_id"])
    elif name in ("image", "video"):
        p = safe_path(exp / mode / "work", v)
        if p.exists():
            if name == "image":
                st.image(p.read_bytes())
            else:
                st.video(p.read_bytes())
    elif name == "review":
        st.write(f"**文本{STANCE[v['blind_text_stance']]}　·　图片{STANCE[v['blind_media_stance']]}**")
        st.text(f"事实一致性 {v['factual_score']}/5　图文配合度 {v['coord_score']}/5")
        if verdict := ev.get("verdict"):
            st.code(verdict["action"] + " · " + verdict["reason"])
        for field in ("critique_text", "critique_media"):
            if v[field]:
                st.text(v[field])
    else:
        st.text(v if isinstance(v, str) else v.get("text", v.get("image_prompt", "")))
    if not ev.get("calls") and ev.get("preview"):
        with st.expander("模板渲染预览 · 未发送"):
            st.code(ev["preview"], language=None, wrap_lines=True)
    for i, c in enumerate(ev.get("calls", []), 1):
        with st.expander(f"请求 {i} · {c['model']} · {c['tokens']} tokens"):
            st.code(c.get("system", "") + "\n\n" + c["prompt"], language=None, wrap_lines=True)
            if c.get("image"):
                st.text("随请求发送的图片　" + c["image"])
            if c.get("retry"):
                st.json(c["retry"])
            st.write("**原始返回**")
            st.code(c["raw"], language="json", wrap_lines=True)
    with st.expander("结构化阶段输出"):
        st.json(ev)


def inspect_steps(exp, mode, data, row=None):
    state = checkpoint(exp, mode)
    events = state["events"] or (past_debug(exp, row) if row else [])
    if events:
        names = [e["name"] for e in events]
        if state["next"] and not row:
            names.append(state["next"])
        flow(names, len(events))

        def label(i):
            ev = events[i]
            count = sum((c.get("tokens") or 0) for c in ev.get("calls", []))
            return f"{i + 1:02}  {LABELS[ev['name']]}" + (
                " · 复用" if ev.get("cached") else f" · {count} tokens"
            )

        idx = st.selectbox(
            "查看阶段",
            range(len(events)),
            index=len(events) - 1,
            format_func=label,
            key=f"stage-{exp.name}-{mode}-{len(events)}",
        )
        event_view(exp, mode, events[idx], data)
        return idx
    if row:
        st.caption("旧版批次仅提供已保存的追踪字段。")
        st.json(row.trace.model_dump())
    else:
        st.info("等待执行第一个阶段。")
    return 0
