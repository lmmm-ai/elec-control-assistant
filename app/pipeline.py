from __future__ import annotations

import json
import re
from typing import Any

from app import config, db, llm, prompts
from app.kb import get_kb


CITATION_RE = re.compile(r"\[(P\d+|S\d+|M\d+)\]")
CITATION_ALIAS_RE = re.compile(r"\[citation\s*[:：]\s*([PSM]\d+)\]", re.IGNORECASE)
MALFORMED_CITATION_RE = re.compile(r"\[[PSM][?？]")


def _join_list(value: Any) -> str:
    if isinstance(value, list):
        return "；".join(str(x) for x in value)
    return str(value or "")


def format_problem(doc: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"[{doc['id']}] {doc.get('year', '')} {doc.get('title', '')}",
            f"来源：{doc.get('source_url', '')}",
            f"任务：{doc.get('task', '')}",
            f"控制目标：{doc.get('control_target', '')}",
            f"控制量：{_join_list(doc.get('controlled_variables'))}",
            f"测量量：{_join_list(doc.get('measured_variables'))}",
            f"硬指标：{_join_list(doc.get('hard_requirements'))}",
            f"软指标：{_join_list(doc.get('soft_requirements'))}",
            f"测试条件：{_join_list(doc.get('test_conditions'))}",
            f"控制难点：{_join_list(doc.get('control_challenges'))}",
            f"赛题原文：{(doc.get('full_text') or '')[:3500]}",
        ]
    )


def focus_problem_text(text: str) -> str:
    """Use the task/requirement section rather than the generic cover page."""

    title = next((ln.strip().lstrip("# ").strip() for ln in text.splitlines() if ln.strip()), "")
    match = re.search(r"(?:^|\n)\s*(?:#+\s*)?(?:一|1)\s*[、.．]?\s*任务", text)
    body = text[match.start() :] if match else text
    return (title + "\n" + body).strip()


def format_scheme(doc: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"[{doc['id']}] {doc.get('name', '')}（{doc.get('category', '')}）",
            f"适用：{doc.get('applicable', '')}",
            f"结构：{doc.get('structure', '')}",
            f"测量：{doc.get('measurement', '')}",
            f"实现要点：{doc.get('implementation', '')}",
            f"优点：{_join_list(doc.get('advantages'))}",
            f"风险：{_join_list(doc.get('risks'))}",
            f"关注指标：{', '.join(doc.get('metrics', []))}",
        ]
    )


def format_metric(doc: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"[{doc['id']}] {doc.get('name', '')}",
            f"定义：{doc.get('definition', '')}",
            f"测量方法：{doc.get('measurement', '')}",
            f"注意点：{doc.get('pitfalls', '')}",
        ]
    )


def retrieve_context(
    problem_text: str,
    *,
    use_kb: bool = True,
    top_problems: int = 4,
    top_schemes: int = 6,
    top_metrics: int = 5,
) -> dict[str, Any]:
    kb = get_kb()
    if not use_kb:
        return {
            "problems": [],
            "schemes": [],
            "metrics": [],
            "context": "（本次未使用知识库）",
            "sources": [],
        }
    query_text = focus_problem_text(problem_text)
    query_vec = kb.embed_query(query_text)
    problems = kb.search_problems(query_text, k=top_problems, query_vec=query_vec)
    schemes = kb.search_schemes(query_text, k=top_schemes, query_vec=query_vec)
    metrics = kb.search_metrics(query_text, k=top_metrics, query_vec=query_vec)
    blocks = []
    if problems:
        blocks.append("## 相似往届控制类赛题\n" + "\n\n".join(format_problem(x) for x in problems))
    if schemes:
        blocks.append("## 控制方案卡片\n" + "\n\n".join(format_scheme(x) for x in schemes))
    if metrics:
        blocks.append("## 测试指标卡片\n" + "\n\n".join(format_metric(x) for x in metrics))
    sources = []
    for kind, docs in (("problem", problems), ("scheme", schemes), ("metric", metrics)):
        for doc in docs:
            sources.append(
                {
                    "type": kind,
                    "id": doc["id"],
                    "title": doc.get("title") or doc.get("name") or "",
                    "year": doc.get("year"),
                    "source_url": doc.get("source_url", ""),
                    "score": doc.get("_score"),
                }
            )
    return {
        "problems": problems,
        "schemes": schemes,
        "metrics": metrics,
        "context": "\n\n".join(blocks),
        "sources": sources,
    }


def validate_citations(output: str, available_ids: set[str]) -> dict[str, Any]:
    cited = list(dict.fromkeys(CITATION_RE.findall(output)))
    available = sorted(available_ids)
    return {
        "cited": cited,
        "available": available,
        "invalid": [x for x in cited if x not in available_ids],
        "has_citations": bool(cited),
        "malformed": MALFORMED_CITATION_RE.findall(output),
    }


def analyze_problem(
    problem_text: str,
    *,
    title: str | None = None,
    model: str | None = None,
    use_kb: bool = True,
    save: bool = True,
    meta: str = "ui",
    top_problems: int = 4,
    top_schemes: int = 6,
    top_metrics: int = 5,
) -> dict[str, Any]:
    if not problem_text.strip():
        raise ValueError("赛题文本为空，请先粘贴控制类赛题内容。")
    kb = get_kb()
    model_name = model or config.LLM_MODEL
    retrieval = retrieve_context(
        problem_text,
        use_kb=use_kb,
        top_problems=top_problems,
        top_schemes=top_schemes,
        top_metrics=top_metrics,
    )
    messages = prompts.build_messages(problem_text, retrieval["context"], kb.checklist)
    result = llm.chat(messages, model=model_name, meta=meta, max_tokens=16000)
    output = CITATION_ALIAS_RE.sub(r"[\1]", result["content"])
    if not output.strip():
        raise llm.LLMError("模型返回内容为空，可能是推理 token 用尽或接口异常，请重试或换用其他模型。")
    available_ids = {s["id"] for s in retrieval["sources"]}
    check = validate_citations(output, available_ids)
    analysis = {
        "output": output,
        "sources": retrieval["sources"],
        "retrieval": {
            "problems": [
                {"id": x["id"], "title": x.get("title"), "score": x.get("_score")}
                for x in retrieval["problems"]
            ],
            "schemes": [
                {"id": x["id"], "title": x.get("name"), "score": x.get("_score")}
                for x in retrieval["schemes"]
            ],
            "metrics": [
                {"id": x["id"], "title": x.get("name"), "score": x.get("_score")}
                for x in retrieval["metrics"]
            ],
        },
        "citation_check": check,
        "model": model_name,
        "use_kb": use_kb,
        "prompt_version": prompts.PROMPT_VERSION,
        "latency_ms": result.get("latency_ms", 0),
        "usage": result.get("usage", {}),
        "finish_reason": result.get("finish_reason"),
    }
    if save:
        if not title:
            first_line = next((ln.strip() for ln in problem_text.splitlines() if ln.strip()), "未命名分析")
            title = first_line[:40]
        analysis["record_id"] = db.save_analysis(
            title=title,
            problem_text=problem_text,
            model=model_name,
            prompt_version=prompts.PROMPT_VERSION,
            use_kb=use_kb,
            output=output,
            sources=retrieval["sources"],
            retrieval=analysis["retrieval"],
            citation_check=check,
            latency_ms=analysis["latency_ms"],
            usage=analysis["usage"],
        )
    return analysis


def follow_up(
    *,
    problem_text: str,
    analysis_output: str,
    history: list[tuple[str, str]],
    question: str,
    model: str,
) -> dict[str, Any]:
    if not question.strip():
        raise ValueError("追问内容为空。")
    messages = prompts.build_followup_messages(problem_text, analysis_output, history, question)
    result = llm.chat(messages, model=model, meta="followup", max_tokens=5000)
    return {
        "answer": result["content"],
        "model": model,
        "latency_ms": result.get("latency_ms", 0),
        "usage": result.get("usage", {}),
        "finish_reason": result.get("finish_reason"),
    }


def compare_schemes(
    *,
    scheme_ids: list[str],
    problem_id: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    kb = get_kb()
    schemes = []
    for sid in scheme_ids:
        doc = kb.by_id(sid)
        if doc and doc.get("id", "").startswith("S"):
            schemes.append(doc)
    if len(schemes) < 2:
        raise ValueError("至少选择 2 个控制方案。")
    problem = kb.by_id(problem_id) if problem_id else None
    problem_text = problem.get("full_text", "") if problem else ""
    metric_ids = []
    for s in schemes:
        metric_ids.extend(s.get("metrics", []))
    metric_ids = list(dict.fromkeys(metric_ids))
    metric_docs = [d for mid in metric_ids if (d := kb.by_id(mid))]
    scheme_context = "\n\n".join(format_scheme(s) for s in schemes)
    metric_context = "\n\n".join(format_metric(m) for m in metric_docs)
    names = "；".join(f"{s['id']} {s.get('name', '')}" for s in schemes)
    messages = prompts.build_compare_messages(problem_text, scheme_context, metric_context, names)
    result = llm.chat(messages, model=model or config.LLM_MODEL, meta="compare", max_tokens=9000)
    available_ids = {s["id"] for s in schemes} | {m["id"] for m in metric_docs}
    if problem:
        available_ids.add(problem["id"])
    check = validate_citations(result["content"], available_ids)
    sources = [
        {"type": "scheme", "id": s["id"], "title": s.get("name", ""), "score": None}
        for s in schemes
    ] + [
        {"type": "metric", "id": m["id"], "title": m.get("name", ""), "score": None}
        for m in metric_docs
    ]
    if problem:
        sources.insert(
            0,
            {
                "type": "problem",
                "id": problem["id"],
                "title": problem.get("title", ""),
                "source_url": problem.get("source_url", ""),
                "score": None,
            },
        )
    return {
        "output": result["content"],
        "model": model or config.LLM_MODEL,
        "sources": sources,
        "citation_check": check,
        "latency_ms": result.get("latency_ms", 0),
        "finish_reason": result.get("finish_reason"),
        "usage": result.get("usage", {}),
    }


def analyze_external_problem(
    problem_text: str,
    *,
    model: str | None = None,
    meta: str = "external_experience",
) -> dict[str, Any]:
    """Experimental analysis for non-control-category electronic/embedded contests."""

    if not problem_text.strip():
        raise ValueError("题目文本为空。")
    model_name = model or config.LLM_MODEL
    messages = prompts.build_external_messages(problem_text)
    result = llm.chat(messages, model=model_name, meta=meta, max_tokens=20000)
    return {
        "output": result["content"],
        "model": model_name,
        "latency_ms": result.get("latency_ms", 0),
        "usage": result.get("usage", {}),
        "finish_reason": result.get("finish_reason"),
        "prompt_version": "external-v1",
    }


def _parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.S)
        if not match:
            raise ValueError("模型没有返回可解析的 JSON 对象。")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("模型返回的 JSON 顶层不是对象。")
    return value


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def _clean_matrix(
    matrix: dict[str, Any],
    problem_text: str,
    available_ids: set[str],
) -> dict[str, Any]:
    invalid_refs: set[str] = set()
    requirements = matrix.get("requirements") if isinstance(matrix.get("requirements"), list) else []
    tests = matrix.get("tests") if isinstance(matrix.get("tests"), list) else []
    risks = matrix.get("risks") if isinstance(matrix.get("risks"), list) else []
    summary = matrix.get("summary") if isinstance(matrix.get("summary"), dict) else {}

    clean_requirements = []
    for i, item in enumerate(requirements, 1):
        if not isinstance(item, dict):
            continue
        schemes = [str(x) for x in item.get("schemes", []) if str(x) in available_ids and str(x).startswith("S")]
        metrics = [str(x) for x in item.get("metrics", []) if str(x) in available_ids and str(x).startswith("M")]
        for raw_id in list(item.get("schemes", [])) + list(item.get("metrics", [])):
            if str(raw_id) not in available_ids:
                invalid_refs.add(str(raw_id))
        evidence = str(item.get("evidence", "") or "").strip()
        status = str(item.get("status", "unverified")).lower()
        if status not in {"covered", "partial", "unverified", "gap"}:
            status = "unverified"
        clean_requirements.append(
            {
                "id": str(item.get("id") or f"R{i}"),
                "requirement": str(item.get("requirement", "") or ""),
                "type": str(item.get("type", "unknown")).lower(),
                "evidence": evidence,
                "schemes": schemes,
                "metrics": metrics,
                "test": str(item.get("test", "") or ""),
                "status": status,
                "evidence_verified": bool(evidence and evidence != "原文未明确" and _norm_text(evidence) in _norm_text(problem_text)),
            }
        )

    clean_tests = []
    for i, item in enumerate(tests, 1):
        if not isinstance(item, dict):
            continue
        clean_tests.append(
            {
                "id": str(item.get("id") or f"T{i}"),
                "requirement_ids": [str(x) for x in item.get("requirement_ids", [])],
                "purpose": str(item.get("purpose", "") or ""),
                "condition": str(item.get("condition", "") or ""),
                "measure": str(item.get("measure", "") or ""),
                "pass_criteria": str(item.get("pass_criteria", "") or ""),
                "status": str(item.get("status", "pending") or "pending"),
            }
        )

    clean_risks = []
    for i, item in enumerate(risks, 1):
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity", "medium")).lower()
        if severity not in {"high", "medium", "low"}:
            severity = "medium"
        clean_risks.append(
            {
                "id": str(item.get("id") or f"K{i}"),
                "risk": str(item.get("risk", "") or ""),
                "severity": severity,
                "mitigation": str(item.get("mitigation", "") or ""),
                "requirement_ids": [str(x) for x in item.get("requirement_ids", [])],
            }
        )

    clean_summary = {
        "recommended_scheme": str(summary.get("recommended_scheme", "") or ""),
        "backup_scheme": str(summary.get("backup_scheme", "") or ""),
        "confidence": str(summary.get("confidence", "medium")).lower(),
        "top_risk": str(summary.get("top_risk", "") or ""),
        "next_step": str(summary.get("next_step", "") or ""),
        "key_uncertainties": [str(x) for x in summary.get("key_uncertainties", [])],
    }
    if clean_summary["confidence"] not in {"high", "medium", "low"}:
        clean_summary["confidence"] = "medium"
    return {
        "summary": clean_summary,
        "requirements": clean_requirements,
        "tests": clean_tests,
        "risks": clean_risks,
        "invalid_refs": sorted(invalid_refs),
    }


def review_proposal(
    problem_text: str,
    proposal_text: str,
    *,
    title: str | None = None,
    model: str | None = None,
    use_kb: bool = True,
    save: bool = True,
    meta: str = "review",
) -> dict[str, Any]:
    if not problem_text.strip():
        raise ValueError("赛题文本为空。")
    if not proposal_text.strip():
        raise ValueError("请先填写队伍方案草稿。")
    kb = get_kb()
    model_name = model or config.LLM_MODEL
    retrieval = retrieve_context(problem_text, use_kb=use_kb)
    messages = prompts.build_review_messages(
        problem_text,
        proposal_text,
        retrieval["context"],
        kb.checklist,
    )
    result = llm.chat(messages, model=model_name, meta=meta, max_tokens=16000)
    output = CITATION_ALIAS_RE.sub(r"[\1]", result["content"])
    if not output.strip():
        raise llm.LLMError("评审结果为空，请重试或换用其他模型。")
    available_ids = {s["id"] for s in retrieval["sources"]}
    check = validate_citations(output, available_ids)
    review = {
        "output": output,
        "problem_text": problem_text,
        "proposal_text": proposal_text,
        "sources": retrieval["sources"],
        "citation_check": check,
        "model": model_name,
        "use_kb": use_kb,
        "prompt_version": "review-v1",
        "latency_ms": result.get("latency_ms", 0),
        "usage": result.get("usage", {}),
        "finish_reason": result.get("finish_reason"),
    }
    if save:
        if not title:
            first_line = next((ln.strip() for ln in problem_text.splitlines() if ln.strip()), "方案评审")
            title = f"方案评审：{first_line[:36]}"
        review["record_id"] = db.save_review(
            title=title,
            problem_text=problem_text,
            proposal_text=proposal_text,
            model=model_name,
            prompt_version="review-v1",
            use_kb=use_kb,
            output=output,
            sources=retrieval["sources"],
            citation_check=check,
            latency_ms=review["latency_ms"],
            usage=review["usage"],
        )
    return review


def extract_matrix(
    problem_text: str,
    analysis_output: str,
    sources: list[dict[str, Any]] | None = None,
    *,
    analysis_id: int | None = None,
    model: str | None = None,
    save: bool = True,
    meta: str = "matrix",
) -> dict[str, Any]:
    if not analysis_output.strip():
        raise ValueError("已有分析结果为空。")
    sources = sources or []
    available_ids = {str(s.get("id")) for s in sources if s.get("id")}
    model_name = model or config.LLM_MODEL
    messages = prompts.build_matrix_messages(problem_text, analysis_output, sorted(available_ids))
    result = llm.chat(messages, model=model_name, meta=meta, max_tokens=16000)
    matrix = _clean_matrix(_parse_json_object(result["content"]), problem_text, available_ids)
    if not matrix["requirements"]:
        raise ValueError("追溯矩阵没有抽取到需求项，请重试。")
    data = {
        "matrix": matrix,
        "analysis_id": analysis_id,
        "sources": sources,
        "available_ids": sorted(available_ids),
        "model": model_name,
        "prompt_version": "matrix-v1",
        "latency_ms": result.get("latency_ms", 0),
        "usage": result.get("usage", {}),
        "finish_reason": result.get("finish_reason"),
    }
    if save and analysis_id:
        data["matrix_record_id"] = db.save_matrix(
            analysis_id=analysis_id,
            model=model_name,
            matrix=matrix,
            latency_ms=data["latency_ms"],
            usage=data["usage"],
        )
    return data


def build_decision_brief(
    problem_text: str,
    analysis_output: str,
    matrix: dict[str, Any],
    *,
    available_ids: set[str] | None = None,
    model: str | None = None,
    meta: str = "brief",
) -> dict[str, Any]:
    model_name = model or config.LLM_MODEL
    messages = prompts.build_brief_messages(problem_text, analysis_output, matrix)
    result = llm.chat(messages, model=model_name, meta=meta, max_tokens=5000)
    output = CITATION_ALIAS_RE.sub(r"[\1]", result["content"])
    check = validate_citations(output, available_ids or set())
    return {
        "output": output,
        "model": model_name,
        "prompt_version": "brief-v1",
        "citation_check": check,
        "latency_ms": result.get("latency_ms", 0),
        "usage": result.get("usage", {}),
        "finish_reason": result.get("finish_reason"),
    }
