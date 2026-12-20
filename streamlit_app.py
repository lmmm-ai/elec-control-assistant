from __future__ import annotations

import io
import random
import sys
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app import config, db, llm, pipeline
from app.kb import get_kb


st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _kb():
    return get_kb()


kb = _kb()

EXAMPLES = {
    "不载入示例": None,
    "2025 E 简易自行瞄准装置": "P05",
    "2024 H 自动行驶小车": "P07",
    "2026 H 车载平衡滚球运动控制系统": "P01",
    "2023 E 运动目标控制与自动追踪系统": "P08",
}

EXTERNAL_DIR = ROOT / "materials" / "new_problems"
EXTERNAL_EXAMPLES = {
    "不载入": None,
    "2026 蓝桥杯嵌入式省赛（工业管路监控）": "bluebridge_17th_provincial_problem.md",
    "2026 嵌赛 NXP：视觉 + EtherCAT 智能机器人": "nxp_2026_vision_ethercat.md",
    "2026 嵌赛 NXP：轻量工业 HMI": "nxp_2026_industrial_hmi.md",
}

GUIDE_TEXT = """
### 这个助手做什么

输入电赛控制类赛题后，系统会：

1. 拆解控制目标、控制量、测量量、硬指标、测试条件和待确认信息；
2. 从知识库检索往届控制类赛题、控制方案卡片和测试指标卡片；
3. 给出 2~3 个控制方案候选与对比；
4. 生成测试计划、风险清单和自查表。

### 它不做什么

- 不推荐主控芯片，不生成寄存器配置、完整代码或接线图；
- 不连接开发板，不做在线调试；
- 不生成最终参赛电路，不自动整定 PID 参数；
- 不替代参赛队、指导老师或现场测试。

### 使用建议

- 尽量粘贴完整赛题原文，尤其是任务、要求、说明和测试条件；
- 关注输出中的“待确认信息”和“风险”部分；
- 所有控制方案都应回到题目指标和实际测试中验证；
- 引用编号用于回溯知识库，不能把模型输出当成官方评分点。

### 外赛体验

- “外赛体验”页签用于蓝桥杯嵌入式、嵌入式芯片与系统设计竞赛等非电赛控制类题目；
- 该模式允许讨论主控、外设、寄存器和程序模块，但不生成完整工程代码；
- 它不接入电赛控制类知识库，也不写入“我的记录”，与主项目范围分开。

### 知识来源

历届赛题来自全国大学生电子设计竞赛培训网：<https://www.nuedc-training.com.cn/index/news/details/new_id/323>。
控制方案卡片和测试指标卡片为课程团队整理，用于学习讨论。
"""


def _set_example() -> None:
    choice = st.session_state.get("example_select")
    if not choice or choice == "不载入示例":
        return
    doc = kb.by_id(EXAMPLES[choice])
    if doc:
        st.session_state["problem_text_input"] = doc["full_text"]
        st.session_state["analysis_title"] = f"{doc.get('year', '')} {doc.get('title', '')}".strip()


def _set_external_example() -> None:
    choice = st.session_state.get("external_example")
    if not choice or choice == "不载入":
        return
    path = EXTERNAL_DIR / EXTERNAL_EXAMPLES[choice]
    if path.exists():
        st.session_state["external_text_input"] = path.read_text(encoding="utf-8")
        st.session_state["external_result"] = None


def _download_text(problem_text: str, title: str, result: dict) -> str:
    lines = [
        f"# {title or '赛题分析'}",
        "",
        f"- 模型：{result.get('model', '')}",
        f"- 使用知识库：{'是' if result.get('use_kb') else '否'}",
        f"- 提示词版本：{result.get('prompt_version', '')}",
        "",
        "## 输入赛题",
        "",
        problem_text,
        "",
        "## 分析结果",
        "",
        result.get("output", ""),
        "",
        "## 检索来源",
        "",
    ]
    for s in result.get("sources", []):
        lines.append(f"- [{s.get('id')}] {s.get('title', '')}（{s.get('type')}，score={s.get('score')}）")
    return "\n".join(lines)


TRAIN_OPTIONS = [
    f"{p['id']} · {p.get('year', '')} · {p.get('title', '')}" for p in kb.problems
]


def _random_train() -> None:
    current = st.session_state.get("train_select")
    pool = [x for x in TRAIN_OPTIONS if x != current] or TRAIN_OPTIONS
    st.session_state["train_select"] = random.choice(pool)


with st.sidebar:
    st.title("🎯 电赛控制类助手")
    st.caption("电赛控制类赛题分析与控制方案选型")
    if config.is_configured():
        st.success("大模型接口已配置")
    else:
        st.error("未配置 LLM_API_KEY，请检查 .env")
    model = st.selectbox("分析模型", config.MODEL_OPTIONS, index=0)
    st.markdown("---")
    st.markdown("### 知识库")
    stats = kb.stats()
    st.write(f"赛题 {stats['problems']} 道")
    st.write(f"控制方案卡片 {stats['schemes']} 张")
    st.write(f"测试指标卡片 {stats['metrics']} 张")
    st.markdown("---")
    with st.expander("使用说明与边界", expanded=False):
        st.markdown(GUIDE_TEXT)
    st.caption("主项目：电赛控制类赛题分析与控制方案选型；外赛体验页为蓝桥杯/嵌入式竞赛体验模式。")
    st.caption("知识来源：全国大学生电子设计竞赛培训网及公开资料；仅供课程学习。")


tab_home, tab_analyze, tab_external, tab_compare, tab_train, tab_kb, tab_records = st.tabs(
    ["工作台", "新赛题分析", "外赛体验", "方案对比", "训练模式", "知识库", "我的记录"]
)


with tab_home:
    st.subheader("控制类备赛工作台")
    st.caption("把往届赛题、控制方案、测试指标和每周备赛流程放在同一个地方。")
    all_records = db.list_analyses(1000)
    metric_cols = st.columns(5)
    metric_cols[0].metric("赛题卡片", stats["problems"])
    metric_cols[1].metric("控制方案", stats["schemes"])
    metric_cols[2].metric("测试指标", stats["metrics"])
    metric_cols[3].metric("自查清单", stats["checklist"])
    metric_cols[4].metric("已保存分析", len(all_records))

    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.markdown("#### 赛题年份分布")
        year_counts = (
            pd.Series([p.get("year") for p in kb.problems], dtype="Int64")
            .value_counts()
            .sort_index()
        )
        st.bar_chart(year_counts)
    with chart_cols[1]:
        st.markdown("#### 控制方案分类")
        category_counts = pd.Series([s.get("category", "未分类") for s in kb.schemes]).value_counts()
        st.bar_chart(category_counts)

    st.markdown("#### 最近的分析记录")
    if all_records:
        recent = pd.DataFrame(
            [
                {
                    "编号": r["id"],
                    "时间": r["created_at"],
                    "标题": r["title"] or "未命名",
                    "模型": r["model"],
                    "知识库": "是" if r["use_kb"] else "否",
                }
                for r in all_records[:5]
            ]
        )
        st.dataframe(recent, width="stretch", hide_index=True)
    else:
        st.info("还没有记录。去“新赛题分析”里跑一道题，或者先去“训练模式”抽一道题热身。")

    st.markdown("#### 建议的备赛流程")
    st.markdown(
        """
1. **抽题热身**：从知识库随机拿一道控制类题，先自己写出硬指标和方案要点；
2. **赛题分析**：把题目贴进“新赛题分析”，让助手给出需求拆解、相似题、方案候选和测试计划；
3. **方案对比**：在“方案对比”里挑 2~3 个方案，做并排比较；
4. **追问细化**：针对某个风险或测试项继续追问，形成自己的备赛笔记。
"""
    )


with tab_analyze:
    st.subheader("输入一道电赛控制类赛题")
    st.caption("可以粘贴赛题原文，或从示例载入后再编辑。分析结果用于方案讨论，不替代队伍和指导老师的判断。")

    st.selectbox(
        "载入示例题目（可选）",
        list(EXAMPLES),
        key="example_select",
        on_change=_set_example,
    )

    uploaded = st.file_uploader(
        "或上传赛题 PDF / 图片（可选；图片会调用视觉模型 OCR）",
        type=["pdf", "png", "jpg", "jpeg"],
        key="problem_file",
    )
    if uploaded is not None and st.button("从文件提取文本", key="extract_problem_text"):
        try:
            if uploaded.name.lower().endswith(".pdf"):
                reader = PdfReader(io.BytesIO(uploaded.getvalue()))
                extracted = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
                if not extracted:
                    st.warning("这个 PDF 没有提取到文字，可能是扫描版；请改传清晰图片或手工粘贴。")
            else:
                with st.spinner("正在识别图片中的赛题文字……"):
                    ocr = llm.ocr_image(
                        uploaded.getvalue(),
                        mime=uploaded.type or "image/png",
                        meta="ui_ocr",
                    )
                extracted = (ocr.get("content") or "").strip()
                if not extracted:
                    st.warning("图片没有识别出有效文字，请换一张更清晰的图片。")
            if extracted:
                st.session_state["problem_text_input"] = extracted
                st.success("已提取并填入下方“赛题文本”，你可以继续编辑。")
        except Exception as e:
            st.error(f"文件提取失败：{e}")

    problem_text = st.text_area(
        "赛题文本",
        height=300,
        key="problem_text_input",
        placeholder="粘贴电赛控制类赛题原文，至少包含任务要求、指标和测试条件……",
    )
    title = st.text_input(
        "记录标题（可选）",
        key="analysis_title",
        placeholder="例如：2025 E 简易自行瞄准装置",
    )
    use_kb = st.checkbox("使用知识库检索（推荐）", value=True, key="use_kb")
    analyze = st.button(
        "开始分析",
        type="primary",
        width="stretch",
        disabled=not config.is_configured(),
    )

    if analyze:
        if not problem_text.strip():
            st.warning("请先输入赛题文本。")
        else:
            with st.spinner(f"正在检索知识库并调用 {model}，请稍候……"):
                try:
                    result = pipeline.analyze_problem(
                        problem_text,
                        title=title or None,
                        model=model,
                        use_kb=use_kb,
                        meta="ui",
                    )
                except Exception as e:
                    st.error(f"分析失败：{e}")
                else:
                    st.session_state["last_analysis"] = result
                    st.session_state["last_problem_text"] = problem_text
                    st.session_state["last_title"] = title or f"{model} 分析"
                    st.session_state["followup_history"] = []
                    st.success("分析完成，已保存到“我的记录”。")

    result = st.session_state.get("last_analysis")
    if result:
        current_problem = st.session_state.get("last_problem_text", problem_text)
        current_title = st.session_state.get("last_title", title)
        st.markdown("---")
        st.caption(
            f"模型：{result.get('model')}　|　使用知识库：{'是' if result.get('use_kb') else '否'}　|　"
            f"耗时：{result.get('latency_ms', 0) / 1000:.1f}s　|　记录编号：{result.get('record_id', '-')}"
        )
        if result.get("finish_reason") == "length":
            st.warning("模型输出达到了本次 token 上限，可能被截断，请重试或换用其他模型。")
        if result.get("citation_check", {}).get("invalid"):
            st.warning("引用校验：发现未在本次检索结果中出现的引用编号，请人工核对输出。")
        elif result.get("citation_check", {}).get("malformed"):
            st.warning("引用校验：发现不规范的引用占位，请人工核对输出。")
        elif result.get("citation_check", {}).get("has_citations"):
            st.success("引用校验：输出中的编号均来自本次检索结果。")
        else:
            st.info("本次输出未检测到引用编号，建议人工检查是否遗漏依据。")

        st.markdown(result.get("output", ""))

        with st.expander("查看本次检索到的知识库片段"):
            if not result.get("sources"):
                st.write("本次未使用知识库。")
            for s in result.get("sources", []):
                label = f"[{s.get('id')}] {s.get('title', '')}（{s.get('type')}，score={s.get('score')}）"
                if s.get("source_url"):
                    st.markdown(f"- {label}　[来源]({s['source_url']})")
                else:
                    st.markdown(f"- {label}")

        with st.expander("继续追问（基于当前分析）", expanded=False):
            history = st.session_state.setdefault("followup_history", [])
            for q, a in history:
                with st.chat_message("user"):
                    st.write(q)
                with st.chat_message("assistant"):
                    st.markdown(a)
            with st.form("followup_form", clear_on_submit=True):
                follow_q = st.text_input(
                    "追问",
                    key="followup_question",
                    placeholder="例如：这个方案最大的工程风险是什么？测试顺序怎么安排？",
                )
                follow_send = st.form_submit_button("发送追问")
            if follow_send:
                if not follow_q.strip():
                    st.warning("请输入追问内容。")
                else:
                    with st.spinner("正在基于当前分析回答……"):
                        try:
                            ans = pipeline.follow_up(
                                problem_text=current_problem,
                                analysis_output=result.get("output", ""),
                                history=history,
                                question=follow_q,
                                model=result.get("model", model),
                            )
                        except Exception as e:
                            st.error(f"追问失败：{e}")
                        else:
                            history.append((follow_q, ans.get("answer", "")))
                            st.session_state["followup_history"] = history
                            st.rerun()

        st.download_button(
            "下载本次分析 Markdown",
            data=_download_text(current_problem, current_title, result),
            file_name="电赛控制类赛题分析.md",
            mime="text/markdown",
            width="stretch",
        )


with tab_external:
    st.subheader("外赛体验")
    st.caption(
        "蓝桥杯嵌入式、嵌入式芯片与系统设计竞赛等非电赛控制类题目的体验分析。"
        "这里允许讨论主控、外设、寄存器和程序模块，但不生成完整工程代码；不接入控制类知识库，也不写入主项目记录。"
    )
    st.selectbox(
        "载入新题（可选）",
        list(EXTERNAL_EXAMPLES),
        key="external_example",
        on_change=_set_external_example,
    )
    external_text = st.text_area(
        "题目文本",
        height=320,
        key="external_text_input",
        placeholder="粘贴蓝桥杯嵌入式、嵌入式竞赛等题目，或从上方载入示例……",
    )
    if st.button(
        "开始体验分析",
        type="primary",
        width="stretch",
        key="external_analyze",
        disabled=not config.is_configured(),
    ):
        if not external_text.strip():
            st.warning("请先输入或载入题目。")
        else:
            with st.spinner(f"正在分析这道非控制类题目（{model}）……"):
                try:
                    external_result = pipeline.analyze_external_problem(
                        external_text,
                        model=model,
                        meta="external_experience",
                    )
                except Exception as e:
                    st.error(f"体验分析失败：{e}")
                else:
                    st.session_state["external_result"] = external_result
                    st.success("体验分析完成。此结果不写入“我的记录”。")
    external_result = st.session_state.get("external_result")
    if external_result:
        st.markdown("---")
        st.caption(
            f"模型：{external_result.get('model')}　|　提示词：{external_result.get('prompt_version')}　|　"
            f"耗时：{external_result.get('latency_ms', 0) / 1000:.1f}s"
        )
        if external_result.get("finish_reason") == "length":
            st.warning("模型输出达到了本次 token 上限，可能被截断。")
        st.markdown(external_result.get("output", ""))
        st.download_button(
            "下载本次体验分析 Markdown",
            data=external_result.get("output", ""),
            file_name="外赛题目体验分析.md",
            mime="text/markdown",
            width="stretch",
        )


with tab_compare:
    st.subheader("控制方案对比")
    st.caption("选择 2~4 个控制方案卡片做并排比较；可以指定一道知识库赛题作为上下文，再生成对比建议。")
    problem_options = ["不指定具体赛题"] + [f"{p['id']} · {p['title']}" for p in kb.problems]
    problem_label = st.selectbox("对比上下文（可选）", problem_options, key="compare_problem")
    problem_id = None if problem_label == "不指定具体赛题" else problem_label.split("·")[0].strip()

    scheme_labels = {f"{s['id']} · {s['name']}": s["id"] for s in kb.schemes}
    scheme_choices = list(scheme_labels)
    selected_labels = st.multiselect(
        "选择 2~4 个控制方案",
        scheme_choices,
        default=scheme_choices[:3],
        key="compare_schemes",
    )
    if len(selected_labels) < 2:
        st.info("至少选择 2 个方案。")
    else:
        selected_ids = [scheme_labels[x] for x in selected_labels]
        selected_docs = [kb.by_id(x) for x in selected_ids if kb.by_id(x)]
        rows = []
        for s in selected_docs:
            metric_names = "；".join(
                f"[{mid}] {kb.by_id(mid).get('name', '')}" for mid in s.get("metrics", []) if kb.by_id(mid)
            )
            rows.append(
                {
                    "方案": f"[{s['id']}] {s['name']}",
                    "分类": s.get("category", ""),
                    "适用场景": s.get("applicable", ""),
                    "控制结构": s.get("structure", ""),
                    "测量": s.get("measurement", ""),
                    "优点": s.get("advantages", ""),
                    "风险": s.get("risks", ""),
                    "关注指标": metric_names,
                }
            )
        st.markdown("#### 基础对比（知识库卡片）")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        if st.button("生成 AI 对比建议", type="primary", key="compare_ai"):
            with st.spinner("正在生成方案对比建议……"):
                try:
                    comparison = pipeline.compare_schemes(
                        scheme_ids=selected_ids,
                        problem_id=problem_id,
                        model=model,
                    )
                except Exception as e:
                    st.error(f"对比生成失败：{e}")
                else:
                    st.session_state["compare_result"] = comparison
                    st.session_state["compare_key"] = (problem_id, tuple(selected_ids), model)

        comparison = st.session_state.get("compare_result")
        compare_key = st.session_state.get("compare_key")
        if comparison and compare_key == (problem_id, tuple(selected_ids), model):
            st.markdown("---")
            st.caption(
                f"模型：{comparison.get('model')}　|　耗时：{comparison.get('latency_ms', 0) / 1000:.1f}s"
            )
            if comparison.get("citation_check", {}).get("invalid"):
                st.warning("引用校验：发现未在本次方案/指标卡片中出现的编号，请人工核对。")
            st.markdown(comparison.get("output", ""))
            with st.expander("查看本次对比引用的卡片"):
                for s in comparison.get("sources", []):
                    st.markdown(f"- [{s.get('id')}] {s.get('title', '')}（{s.get('type')}）")


with tab_train:
    st.subheader("赛题训练")
    st.caption("从知识库随机抽一道控制类赛题，先自己拆需求，再张开结构化参考。训练题来自知识库，不包含留出测试题。")
    st.selectbox("选择训练题", TRAIN_OPTIONS, key="train_select")
    st.button("随机换一题", on_click=_random_train, key="train_random")
    train_label = st.session_state.get("train_select", TRAIN_OPTIONS[0])
    train_id = train_label.split("·")[0].strip()
    train_doc = kb.by_id(train_id)
    if train_doc:
        st.markdown(f"### {train_doc['id']} · {train_doc.get('year', '')} · {train_doc.get('title', '')}")
        st.markdown(f"**任务**：{train_doc.get('task', '')}")
        with st.expander("查看完整赛题文本", expanded=False):
            st.markdown(train_doc.get("full_text", ""))
        st.text_area(
            "我的拆解 / 方案要点（练习区，不会自动评分）",
            height=140,
            key="train_plan",
            placeholder="先写出控制目标、控制量、测量量、硬指标和你想验证的控制方案……",
        )
        show_ref = st.checkbox("显示结构化参考", key="train_show_ref")
        if show_ref:
            st.markdown("#### 硬指标")
            for x in train_doc.get("hard_requirements", []):
                st.markdown(f"- {x}")
            st.markdown("#### 测试条件")
            for x in train_doc.get("test_conditions", []):
                st.markdown(f"- {x}")
            st.markdown("#### 控制难点")
            for x in train_doc.get("control_challenges", []):
                st.markdown(f"- {x}")
            with st.expander("对照自查清单", expanded=False):
                for i, item in enumerate(kb.checklist, 1):
                    st.write(f"{i}. {item}")


with tab_kb:
    st.subheader("知识库")
    st.caption("知识库内容来自公开赛题、公开资料和课程团队整理的控制方案/测试指标卡片。")
    kb_tabs = st.tabs(["赛题", "控制方案", "测试指标", "自查清单"])

    with kb_tabs[0]:
        q = st.text_input("搜索赛题", key="kb_search_problems", placeholder="输入关键词，例如 云台 / 循线 / 平衡")
        years = ["全部"] + sorted({p.get("year") for p in kb.problems if p.get("year") is not None})
        year = st.selectbox("年份筛选", years, key="kb_year")
        items = kb.search_problems(q, k=8) if q.strip() else kb.problems
        if year != "全部":
            items = [x for x in items if x.get("year") == year]
        st.caption(f"显示 {len(items)} 道赛题")
        for p in items:
            with st.expander(
                f"{p['id']} · {p.get('year', '')} · {p.get('title', '')}", expanded=False
            ):
                st.markdown(
                    f"**任务**：{p.get('task', '')}\n\n"
                    f"**控制目标**：{p.get('control_target', '')}\n\n"
                    f"**控制量**：{'；'.join(p.get('controlled_variables', []))}\n\n"
                    f"**测量量**：{'；'.join(p.get('measured_variables', []))}\n\n"
                    f"**硬指标**：\n" + "\n".join(f"- {x}" for x in p.get("hard_requirements", []))
                )
                if p.get("source_url"):
                    st.markdown(f"[赛题来源]({p['source_url']})")

    with kb_tabs[1]:
        q = st.text_input("搜索控制方案", key="kb_search_schemes", placeholder="例如 串级 / 视觉伺服 / 抗饱和")
        categories = ["全部"] + sorted({s.get("category", "未分类") for s in kb.schemes})
        category = st.selectbox("分类筛选", categories, key="kb_category")
        items = kb.search_schemes(q, k=14) if q.strip() else kb.schemes
        if category != "全部":
            items = [x for x in items if x.get("category", "未分类") == category]
        st.caption(f"显示 {len(items)} 个方案")
        for s in items:
            with st.expander(f"{s['id']} · {s.get('name', '')}", expanded=False):
                st.markdown(
                    f"**分类**：{s.get('category', '')}\n\n"
                    f"**适用**：{s.get('applicable', '')}\n\n"
                    f"**结构**：{s.get('structure', '')}\n\n"
                    f"**实现要点**：{s.get('implementation', '')}\n\n"
                    f"**优点**：{s.get('advantages', '')}\n\n"
                    f"**风险**：{s.get('risks', '')}"
                )

    with kb_tabs[2]:
        q = st.text_input("搜索测试指标", key="kb_search_metrics", placeholder="例如 超调 / 稳态误差 / 延时")
        items = kb.search_metrics(q, k=14) if q.strip() else kb.metrics
        for m in items:
            with st.expander(f"{m['id']} · {m.get('name', '')}", expanded=False):
                st.markdown(
                    f"**定义**：{m.get('definition', '')}\n\n"
                    f"**测量方法**：{m.get('measurement', '')}\n\n"
                    f"**注意点**：{m.get('pitfalls', '')}"
                )

    with kb_tabs[3]:
        for i, item in enumerate(kb.checklist, 1):
            st.write(f"{i}. {item}")


with tab_records:
    st.subheader("我的记录")
    rows = db.list_analyses(100)
    if not rows:
        st.info("还没有分析记录。先在“新赛题分析”里运行一次。")
    else:
        st.caption(f"共 {len(rows)} 条记录。")
        options = [
            f"#{r['id']} · {r['created_at']} · {r['title'] or '未命名'}" for r in rows
        ]
        selected = st.selectbox("选择一条记录", options, key="record_select")
        rid = int(selected.split("·")[0].strip().lstrip("#"))
        rec = db.get_analysis(rid)
        if rec:
            st.caption(
                f"模型：{rec.get('model')}　|　知识库：{'是' if rec.get('use_kb') else '否'}　|　"
                f"创建时间：{rec.get('created_at')}"
            )
            st.markdown(rec["output"])
            with st.expander("检索来源与引用校验"):
                for s in rec.get("sources", []):
                    st.markdown(f"- [{s.get('id')}] {s.get('title', '')}（{s.get('type')}，score={s.get('score')}）")
                st.json(rec.get("citation_check", {}))
            st.download_button(
                "下载这条记录 Markdown",
                data=_download_text(rec.get("problem_text", ""), rec.get("title") or "", rec),
                file_name=f"电赛控制类赛题分析_{rid}.md",
                mime="text/markdown",
                width="stretch",
            )
