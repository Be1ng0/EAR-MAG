import json

import streamlit as st

from backends import openlux
from dashboard import engine as eng
from dashboard import reports as rep
from dashboard import views as ui
from dashboard.engine import LABELS, MODES_ZH, TEMPLATES, checkpoint, load
from schemas.dataset_io import EvalSample, read_rows
from schemas.prediction_io import MODES

PAGES = ["实验控制台", "Agent 调试", "四模式对比", "实验历史"]
DATA_NAMES = {
    "synthetic": "图书馆预约 · 虚构样例",
    "bus_pilot": "杭州公交 · 本地库",
    "paper_20261215_kb": "论文评测 · 24事件完整库",
    "paper_20261215": "论文评测 · 2026-12-15",
    "mock": "多事件 · 本地库",
}
SS = st.session_state


def go(page, exp=None, mode=None):
    SS.jump = page
    if exp:
        SS.focus = exp.name
    if mode:
        SS.focus_mode = mode
    st.rerun()


def select_exp(paths):
    if not paths:
        st.info("还没有实验记录。请先在实验控制台启动一次运行。")
        st.stop()

    def name(p):
        if (p / "experiment.json").exists():
            meta = load(p / "experiment.json")
            title = meta["label"] or meta["sample"]["event_id"]
            status = "模拟" if meta["config"]["mock_llm"] else "真实"
            return f"{meta['created'].replace('T', ' ')} · {title} · {status} · {p.name[-5:]}"
        return "已有实验 · " + p.name

    index = next((i for i, v in enumerate(paths) if v.name == SS.get("focus")), 0)
    exp = st.selectbox(
        "选择实验", paths, index=index, format_func=name, key="choose_" + str(SS.get("pick", 0))
    )
    SS.focus = exp.name
    return exp


def prompt_editor(base, key, default="parse"):
    opts = list(TEMPLATES)
    agent = st.selectbox(
        "编辑模板",
        opts,
        index=opts.index(default) if default in opts else 0,
        format_func=LABELS.get,
        key="agent_" + key,
    )
    name = TEMPLATES[agent]
    text = st.text_area("提示词模板", base[name], height=260, key=f"tmpl_{key}_{name}")
    st.caption("保留所有 {变量}。模拟模式展示渲染预览，模拟文案不会随提示词改变。")
    edited = dict(base)
    edited[name] = text
    return edited, name


def sidebar(sources):
    with st.sidebar:
        ui.brand()
        st.divider()
        st.markdown("**新实验配置**")
        names = list(sources)
        default = next((name for name in ("bus_pilot", "paper_20261215_kb") if name in sources), names[0])
        key = st.selectbox(
            "事件库",
            names,
            index=names.index(default),
            format_func=lambda k: DATA_NAMES.get(k, k),
        )
        data = sources[key]
        missing_kb = (data / "batch.json").exists() and not load(data / "batch.json")["kb_ready"]
        if missing_kb:
            st.warning("缺少独立检索库。可离线调试全部模式，真实调用仅开放 zero_shot。")
        samples = list(read_rows(data / "eval_dataset.jsonl", EvalSample))
        if not samples:
            st.error("数据集中没有可运行样本。")
            st.stop()
        event = st.selectbox("事件", list(dict.fromkeys(s.event_id for s in samples)))
        claims = list(dict.fromkeys(s.proposition for s in samples if s.event_id == event))
        claim = st.selectbox("命题", claims) if len(claims) > 1 else claims[0]
        pool = [s for s in samples if s.event_id == event and s.proposition == claim]
        stance = st.radio(
            "目标立场",
            list(dict.fromkeys(s.stance for s in pool)),
            format_func=ui.STANCE.get,
            horizontal=True,
        )
        cases = [s for s in pool if s.stance == stance]
        s = (
            st.selectbox("样本", cases, format_func=lambda x: x.sample_id)
            if len(cases) > 1
            else cases[0]
        )
        live = st.toggle("使用 OpenLux", value=False)
        mode = st.selectbox(
            "实验模式",
            ["zero_shot"]
            if live and missing_kb
            else ["full_adaptive", "zero_shot", "pure_retrieval", "always_generate", "all"],
            format_func=lambda m: MODES_ZH.get(m, "全部四种模式"),
        )
        if live:
            st.warning("真实调用将发送事件片段与图片，可能产生费用。")
        else:
            st.caption("仅本地模拟，使用知识库检索和占位生成。")
        with st.expander("检索与审核参数"):
            k = st.slider("文本候选数", 1, 15, 5)
            ki = st.slider("图片候选数", 1, 12, 5)
            rounds = st.slider("最大盲审轮数", 1, 5, 2)
            video = st.toggle("生成或复用视频")
        models = {}
        if live:
            with st.expander("模型选择"):
                models["llm_model"] = st.selectbox(
                    "写作与规划", ["deepseek-v4.1-flash", "deepseek-v4-pro"]
                )
                models["vlm_critic_model"] = st.selectbox(
                    "视觉审核", ["gemini-3-flash-preview", "qwen3-vl-plus"]
                )
                models["t2i_model"] = st.selectbox("文生图", ["gpt-image-2.5-sunburst", "gpt-image-1"])
                if video:
                    models["i2v_model"] = st.selectbox("图生视频", ["viduq2-turbo", "viduq2-pro"])
                st.caption("实际可用性取决于账号与平台。")
        cfg = eng.config(
            live,
            top_k_text=k,
            top_k_image=ki,
            max_reflection_rounds=rounds,
            enable_video=video,
            **models,
        )
        st.divider()
        st.caption("记录保存在本机 outputs/，仅供小组内部研究。")
        return data, pool, s, mode, cfg


def authorize(cfg, key):
    if cfg.mock_llm and cfg.mock_media:
        return True
    try:
        openlux.api_key()
    except (RuntimeError, ValueError, OSError):
        st.error("未找到 OpenLux 凭据。请按 README 配置本机令牌。")
        return False
    return st.checkbox("同意将本次任务内容发送给 OpenLux 并承担 API 费用", key="confirm_" + key)


def execute(exp, data, modes, single=False, live=False):
    with st.status("正在调试", expanded=True) as status:
        for mode in modes:
            try:
                state = eng.advance(
                    exp,
                    data,
                    mode,
                    single=single,
                    allow_live=live,
                    notify=lambda name: st.write(f"{MODES_ZH[mode]}　/　{LABELS[name]}"),
                )
            except Exception as exc:
                status.update(label="运行中断，已保留成功步骤", state="error")
                SS.issue = f"{type(exc).__name__} · 请核对数据、提示词、凭据和网络。"
                return False
            status.update(label=ui.STATUS[state["status"]])
        status.update(state="complete")
    return True


def console(inputs, paths):
    data, pool, s, mode, cfg = inputs
    live = not cfg.mock_llm
    modes = list(MODES) if mode == "all" else [mode]
    ui.task(s, MODES_ZH.get(mode, "四模式对比"))
    if mode == "all":
        st.caption("同一输入分别执行直接生成、纯检索、检索增强生成和自适应。")
    else:
        expected = {
            "zero_shot": ["zero", "image"],
            "pure_retrieval": ["parse", "retrieve", "route", "write"],
            "always_generate": ["parse", "retrieve", "route", "write", "translate", "image", "review"],
            "full_adaptive": ["parse", "retrieve", "route", "write", "review"],
        }
        ui.flow(expected[mode])
        if mode == "full_adaptive":
            st.caption("自适应模式优先复用合适的原图，需要时进入绘图与修订分支。")
    left, right = st.columns([3, 2])
    with left:
        label = st.text_input("实验名称", placeholder="选填，例如 站台视角 A", max_chars=60)
    with right:
        batch = st.selectbox("执行范围", ["当前样本"] + (["同命题全部样本"] if len(pool) > 1 else []))
    targets = [s] if batch == "当前样本" else pool
    defaults = eng.prompts()
    with st.expander(f"提示词配置 · 已修改 {sum(v != defaults[k] for k, v in SS.drafts.items())} 份"):
        edited, name = prompt_editor(SS.drafts, "new" + str(SS.get("version", 0)))
        a, b = st.columns(2)
        if a.button("应用到新实验", icon=":material/save:"):
            try:
                eng.validate_prompt(eng.prompts()[name], edited[name])
            except ValueError as err:
                st.error(str(err))
            else:
                SS.drafts = edited
                SS.version = SS.get("version", 0) + 1
                st.rerun()
        if b.button("恢复全部默认模板"):
            SS.drafts = eng.prompts()
            SS.version = SS.get("version", 0) + 1
            st.rerun()
    if len(targets) * len(modes) > 1:
        st.info(f"将运行 {len(targets)} 个样本 × {len(modes)} 种模式。每个样本单独存档。")
    allowed = authorize(cfg, f"new_{s.sample_id}_{mode}_{len(targets)}_{cfg.enable_video}")
    a, b = st.columns(2)
    run = a.button(
        "开始运行", icon=":material/play_arrow:", type="primary", width="stretch", disabled=not allowed
    )
    step = b.button(
        "单步调试",
        icon=":material/step_over:",
        width="stretch",
        disabled=not allowed or len(modes) * len(targets) != 1,
    )
    if run or step:
        for sample in targets:
            exp = eng.create(data, sample, cfg, modes, SS.drafts, label=label)
            ok = execute(exp, data, modes, step, live)
            if not ok:
                break
        go(2 if ok and len(modes) > 1 else 1, exp, modes[0] if len(modes) == 1 else None)
    st.divider()
    st.markdown("#### 最近实验")
    if not paths:
        st.caption("暂无记录。选择当前样本，点击“单步调试”即可查看解析结果。")
    for path in paths[:3]:
        with st.container(border=True):
            one, two = st.columns([4, 1], vertical_alignment="center")
            if (path / "experiment.json").exists():
                meta = load(path / "experiment.json")
                one.text(
                    (meta["label"] or meta["sample"]["event_id"])
                    + " · "
                    + ui.STANCE[meta["sample"]["stance"]]
                )
                one.caption(
                    meta["created"].replace("T", " ")
                    + "　·　"
                    + ("离线" if meta["config"]["mock_llm"] else "真实")
                    + "　·　"
                    + " / ".join(MODES_ZH[m] for m in meta["modes"])
                )
            else:
                one.text(path.name)
            if two.button("回放", key="open_" + path.name, icon=":material/history:"):
                go(1, path)


def exports(exp, rows):
    if not rows:
        return
    one, two, three = st.columns(3)
    one.download_button(
        "图文报告",
        rep.report(exp, rows),
        exp.name + ".html",
        "text/html",
        icon=":material/download:",
        width="stretch",
    )
    two.download_button("指标 CSV", rep.table_csv(rows), exp.name + ".csv", "text/csv", width="stretch")
    three.download_button(
        "结果 JSONL",
        "".join(r.model_dump_json() + "\n" for r in rows),
        exp.name + ".jsonl",
        width="stretch",
    )
    st.caption("报告含原图与可用的提示词、模型输出。分享前请检查数据授权。")


def dataset_for(meta, sources):
    return next((d for d in sources.values() if d.name == meta.get("dataset")), None)


def inspect_run(paths, sources):
    exp = select_exp(paths)
    rows = rep.results(exp)
    meta = load(exp / "experiment.json") if (exp / "experiment.json").exists() else None
    if message := SS.pop("issue", None):
        st.error(message)
    if meta:
        opts = meta["modes"]
        default = SS.get("focus_mode")
        mode = st.selectbox(
            "调试模式",
            opts,
            format_func=MODES_ZH.get,
            index=opts.index(default) if default in opts else 0,
            key="inspect_" + exp.name,
        )
        s = EvalSample.model_validate(meta["sample"])
        row = next((r for r in rows if r.method == mode), None)
        data = dataset_for(meta, sources)
        cfg = eng.Config.model_validate(meta["config"])
        state = checkpoint(exp, mode)
        st.text(s.proposition)
        st.caption(
            f"{ui.STANCE[s.stance]}　·　{'离线模拟' if cfg.mock_llm else 'OpenLux 真实任务'}　·　{ui.STATUS[state['status']]}　·　{exp.name}"
        )
        if state.get("error"):
            st.error("失败阶段　" + LABELS.get(state.get("next"), "保存") + "　·　" + state["error"])
        if not cfg.mock_llm:
            st.warning("此实验使用真实模型。重跑或继续执行会发送样本并产生费用。")
        allowed = authorize(cfg, exp.name + mode + str(len(state["events"])))
        if not data:
            st.warning("本机没有原始库，仅能回放。")
        if data and state["status"] != "done":
            left, right = st.columns(2)
            step = left.button(
                "下一步 · " + LABELS.get(state.get("next"), "继续"),
                type="primary",
                disabled=not allowed,
                width="stretch",
            )
            run = right.button("继续到结束", disabled=not allowed, width="stretch")
            if step or run:
                execute(exp, data, [mode], step, not cfg.mock_llm)
                go(1, exp, mode)
    else:
        if not rows:
            st.info("旧批次没有已完成样本。")
            return
        row = st.selectbox("记录", rows, format_func=lambda r: f"{r.sample_id} · {MODES_ZH[r.method]}")
        mode = row.method
        data = sources.get("bus_pilot") if exp.name == "vscode_live_agent_capture" else None
        st.text(row.proposition)
        st.caption("历史批次 · 只读回放")
    if row:
        with st.container(border=True):
            ui.show_result(exp, row)
    st.markdown("#### Agent 运行记录")
    idx = ui.inspect_steps(exp, mode, data, row)
    if meta:
        with st.expander("查看配置、版本与完整检查点"):
            st.json(meta)
            st.json(state)
            st.download_button(
                "下载阶段记录",
                json.dumps(dict(experiment=meta, state=state), ensure_ascii=False, indent=2),
                "trace.json",
            )
        if meta.get("parent"):
            parent = next((p for p in paths if p.name == meta["parent"]), None)
            if parent:
                with st.expander("对照原实验 · " + parent.name):
                    old = checkpoint(parent, mode)["events"]
                    if idx < len(old):
                        ui.event_view(parent, mode, old[idx], data)
                    for before in rep.results(parent):
                        if before.method == mode:
                            ui.show_result(parent, before)
        if data and state["events"]:
            with st.expander("编辑提示词并从所选阶段重跑"):
                st.caption(
                    "保留原实验。新分支复用所选阶段之前的结果。若更早的模板有改动，将从首次受影响处开始。"
                )
                edited, _ = prompt_editor(
                    meta["templates"], exp.name + mode + str(idx), state["events"][idx]["name"]
                )
                if st.button("新建分支并单步执行", disabled=not allowed):
                    try:
                        dest = eng.fork(exp, data, mode, idx, edited)
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        execute(dest, data, [mode], True, not cfg.mock_llm)
                        go(1, dest, mode)
    if row:
        exports(exp, [row])


def compare(paths):
    exp = select_exp(paths)
    rows = rep.results(exp)
    if not rows:
        st.info("当前实验还没有完成的模式。")
        return
    ids = list(dict.fromkeys(r.sample_id for r in rows))
    chosen = st.selectbox("对照样本", ids) if len(ids) > 1 else ids[0]
    group = [r for r in rows if r.sample_id == chosen]
    st.text(group[0].proposition)
    st.caption("同一实验、同一输入。内部审核分数用于调试。直接生成和纯检索没有盲审分。")
    if any(r.runtime_meta.llm_model.startswith("mock-") for r in group):
        st.warning("含模拟结果，仅用于检查程序行为。")
    for col, mode in zip(st.columns(4), MODES):
        with col.container(border=True):
            r = next((r for r in group if r.method == mode), None)
            if r:
                ui.show_result(exp, r, True)
            else:
                st.write("**" + MODES_ZH[mode] + "**")
                st.caption("未运行或未完成")
    st.dataframe(
        [dict(zip(rep.COLUMNS[1:], rep.measurements(r)[1:])) for r in group],
        hide_index=True,
        width="stretch",
    )
    exports(exp, group)


def history_page(paths):
    exp = select_exp(paths)
    rows = rep.results(exp)
    if (exp / "experiment.json").exists():
        meta = load(exp / "experiment.json")
        st.text(meta["sample"]["proposition"])
        st.caption(
            f"{exp.name}　·　Git {meta['code']}　·　"
            + ("离线模拟" if meta["config"]["mock_llm"] else "真实模型")
        )
        if meta.get("parent"):
            st.caption("分支来源　" + meta["parent"])
        for m in meta["modes"]:
            state = checkpoint(exp, m)
            st.text(f"{MODES_ZH[m]}　·　{ui.STATUS[state['status']]}　·　{len(state['events'])} 步")
    a, b, c = st.columns(3)
    a.metric("已完成", len(rows))
    b.metric("模型用量", f"{sum(r.runtime_meta.total_tokens for r in rows):,} tokens")
    c.metric("累计执行", f"{sum(r.runtime_meta.latency_sec for r in rows):.2f} s")
    btn_left, btn_right = st.columns(2)
    if btn_left.button("查看 Agent 记录", width="stretch"):
        go(1, exp)
    if btn_right.button("打开模式对比", width="stretch"):
        go(2, exp)
    if rows:
        st.dataframe(
            [dict(zip(rep.COLUMNS, rep.measurements(r))) for r in rows], hide_index=True, width="stretch"
        )
        exports(exp, rows)
        with st.expander("费用估算 · 按自填单价"):
            st.caption("使用综合单价粗估，不含失败请求、额外修订媒体和复用步骤。实际扣费以平台为准。")
            rate = st.number_input("每千 tokens 综合价格", min_value=0.0, format="%.5f", step=0.001)
            img = st.number_input("每张生成图的价格", min_value=0.0)
            vid = st.number_input("每段生成视频的价格", min_value=0.0)
            cost = sum(
                rate * x.runtime_meta.total_tokens / 1000
                + img * (x.output.image_source == "generated")
                + vid * (x.output.video_source == "i2v_generated")
                for x in rows
                if not x.runtime_meta.llm_model.startswith("mock-")
            )
            st.metric("预估费用", f"{cost:.4f}")


def main():
    st.set_page_config(
        page_title="EAR-MAG · 多智能体实验室", layout="wide", initial_sidebar_state="expanded"
    )
    ui.theme()
    if "drafts" not in SS:
        SS.drafts = eng.prompts()
    if "page" not in SS:
        SS.page = PAGES[0]
    if "jump" in SS:
        SS.page = PAGES[SS.pop("jump")]
        SS.pick = SS.get("pick", 0) + 1
    try:
        sources = eng.datasets()
        inputs = sidebar(sources)
        paths = rep.history()
        ui.heading(SS.get("page") or PAGES[0], not inputs[-1].mock_llm)
        page = (
            st.segmented_control(
                "工作区", PAGES, key="page", label_visibility="collapsed", width="stretch"
            )
            or PAGES[0]
        )
        if page == PAGES[0]:
            console(inputs, paths)
        elif page == PAGES[1]:
            inspect_run(paths, sources)
        elif page == PAGES[2]:
            compare(paths)
        else:
            history_page(paths)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"无法读取实验或数据集（{type(exc).__name__}）。请检查本机文件与配置。")
