from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import jieba
from rank_bm25 import BM25Okapi

from app.config import KB_DIR


jieba.setLogLevel(20)

STOPWORDS = {
    "的", "了", "和", "与", "及", "在", "是", "为", "对", "把", "将", "可", "可以",
    "需", "需要", "要求", "进行", "通过", "一个", "一种", "以及", "或", "由", "从",
    "到", "中", "时", "后", "前", "上", "下", "之", "其", "该", "并", "而", "等",
    "如果", "则", "但", "也", "就", "都", "很", "更", "最", "实现", "设计", "制作",
    "系统", "方法", "问题", "题目", "赛题", "赛区", "全国", "大学生", "电子设计竞赛",
    "本科组", "高职高专组", "设计报告", "测试", "要求", "说明", "任务", "如图",
    "所示", "图", "表", "及", "等", "能够", "能", "应", "须", "不得", "不能",
}


def tokenize(text: str) -> list[str]:
    tokens = [t.strip().lower() for t in jieba.lcut(text) if t.strip()]
    return [t for t in tokens if t not in STOPWORDS]


def _problem_text(p: dict[str, Any]) -> str:
    parts = [
        p.get("title", ""),
        " ".join(p.get("keywords", [])),
        p.get("task", ""),
        p.get("control_target", ""),
        " ".join(p.get("controlled_variables", [])),
        " ".join(p.get("measured_variables", [])),
        " ".join(p.get("hard_requirements", [])),
        " ".join(p.get("soft_requirements", [])),
        " ".join(p.get("test_conditions", [])),
        " ".join(p.get("control_challenges", [])),
        p.get("full_text", ""),
    ]
    return "\n".join(parts)


def _scheme_text(s: dict[str, Any]) -> str:
    return "\n".join(
        [
            s.get("name", ""),
            s.get("category", ""),
            s.get("applicable", ""),
            s.get("structure", ""),
            s.get("measurement", ""),
            s.get("implementation", ""),
            " ".join(s.get("advantages", []) if isinstance(s.get("advantages"), list) else [str(s.get("advantages", ""))]),
            " ".join(s.get("risks", []) if isinstance(s.get("risks"), list) else [str(s.get("risks", ""))]),
        ]
    )


def _metric_text(m: dict[str, Any]) -> str:
    return "\n".join(
        [
            m.get("name", ""),
            m.get("definition", ""),
            m.get("measurement", ""),
            m.get("pitfalls", ""),
        ]
    )


def embedding_text_problem(p: dict[str, Any]) -> str:
    return "\n".join(
        [
            p.get("title", ""),
            " ".join(p.get("keywords", [])),
            p.get("task", ""),
            p.get("control_target", ""),
            " ".join(p.get("controlled_variables", [])),
            " ".join(p.get("measured_variables", [])),
            " ".join(p.get("hard_requirements", [])),
            " ".join(p.get("test_conditions", [])),
            " ".join(p.get("control_challenges", [])),
        ]
    )


def embedding_text_scheme(s: dict[str, Any]) -> str:
    return "\n".join(
        [
            s.get("name", ""),
            s.get("category", ""),
            s.get("applicable", ""),
            s.get("structure", ""),
            s.get("measurement", ""),
            s.get("implementation", ""),
            _join_text(s.get("advantages")),
            _join_text(s.get("risks")),
        ]
    )


def embedding_text_metric(m: dict[str, Any]) -> str:
    return "\n".join(
        [
            m.get("name", ""),
            m.get("definition", ""),
            m.get("measurement", ""),
            m.get("pitfalls", ""),
        ]
    )


def _join_text(value: Any) -> str:
    if isinstance(value, list):
        return " ".join(str(x) for x in value)
    return str(value or "")


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 0.0
    return dot / (na * nb)


class KnowledgeBase:
    def __init__(self) -> None:
        self.problems = json.loads((KB_DIR / "problems.json").read_text(encoding="utf-8"))
        self.schemes = json.loads((KB_DIR / "schemes.json").read_text(encoding="utf-8"))
        self.metrics = json.loads((KB_DIR / "metrics.json").read_text(encoding="utf-8"))
        self.checklist = json.loads((KB_DIR / "checklist.json").read_text(encoding="utf-8"))
        self.embeddings: dict[str, list[float]] = {}
        self.embedding_model = ""
        emb_path = KB_DIR / "embeddings.json"
        if emb_path.exists():
            raw = json.loads(emb_path.read_text(encoding="utf-8"))
            self.embedding_model = raw.get("model", "")
            for item in raw.get("items", []):
                self.embeddings[item["id"]] = item["vector"]
        self._build_indexes()

    def _build_indexes(self) -> None:
        self._problem_corpus = [tokenize(_problem_text(x)) for x in self.problems]
        self._scheme_corpus = [tokenize(_scheme_text(x)) for x in self.schemes]
        self._metric_corpus = [tokenize(_metric_text(x)) for x in self.metrics]
        self._problem_bm25 = BM25Okapi(self._problem_corpus) if self._problem_corpus else None
        self._scheme_bm25 = BM25Okapi(self._scheme_corpus) if self._scheme_corpus else None
        self._metric_bm25 = BM25Okapi(self._metric_corpus) if self._metric_corpus else None

    @staticmethod
    def _search(
        bm25: BM25Okapi | None,
        docs: list[dict[str, Any]],
        query: str,
        k: int,
        query_vec: list[float] | None = None,
        embeddings: dict[str, list[float]] | None = None,
        alpha: float = 0.6,
    ) -> list[dict[str, Any]]:
        if bm25 is None or not docs or not query.strip():
            return []
        q = tokenize(query)
        if not q:
            return []
        bm_scores = [float(x) for x in bm25.get_scores(q)]
        emb_scores = None
        if query_vec and embeddings:
            emb_scores = [_cosine(query_vec, embeddings.get(d["id"], [])) for d in docs]

        def _norm(values: list[float]) -> list[float]:
            lo, hi = min(values), max(values)
            if hi - lo < 1e-9:
                return [0.0 for _ in values]
            return [(v - lo) / (hi - lo) for v in values]

        bm_norm = _norm(bm_scores)
        if emb_scores is not None:
            emb_norm = _norm(emb_scores)
            combined = [alpha * e + (1 - alpha) * b for e, b in zip(emb_norm, bm_norm)]
        else:
            emb_norm = [0.0 for _ in docs]
            combined = bm_norm

        ranked = sorted(zip(combined, docs, bm_scores, emb_norm), key=lambda x: x[0], reverse=True)
        out = []
        for score, doc, bm, em in ranked[: max(1, min(k, len(ranked)))]:
            item = dict(doc)
            item["_score"] = round(float(score), 4)
            item["_bm25"] = round(float(bm), 4)
            item["_embedding"] = round(float(em), 4)
            out.append(item)
        return out

    def embed_query(self, query: str) -> list[float] | None:
        if not self.embeddings:
            return None
        try:
            from app import llm

            # bge-large-zh has a limited input window; the task statement and
            # first requirements are near the beginning, so use a safe prefix.
            vecs = llm.embed_texts([query[:1500]], meta="query_embedding")
            return vecs[0] if vecs else None
        except Exception:
            return None

    def search_problems(
        self, query: str, k: int = 3, query_vec: list[float] | None = None
    ) -> list[dict[str, Any]]:
        return self._search(self._problem_bm25, self.problems, query, k, query_vec, self.embeddings)

    def search_schemes(
        self, query: str, k: int = 5, query_vec: list[float] | None = None
    ) -> list[dict[str, Any]]:
        return self._search(self._scheme_bm25, self.schemes, query, k, query_vec, self.embeddings)

    def search_metrics(
        self, query: str, k: int = 4, query_vec: list[float] | None = None
    ) -> list[dict[str, Any]]:
        return self._search(self._metric_bm25, self.metrics, query, k, query_vec, self.embeddings)

    def by_id(self, doc_id: str) -> dict[str, Any] | None:
        for collection in (self.problems, self.schemes, self.metrics):
            for item in collection:
                if item.get("id") == doc_id:
                    return item
        return None

    def stats(self) -> dict[str, int]:
        return {
            "problems": len(self.problems),
            "schemes": len(self.schemes),
            "metrics": len(self.metrics),
            "checklist": len(self.checklist),
        }


@lru_cache(maxsize=1)
def get_kb() -> KnowledgeBase:
    return KnowledgeBase()
