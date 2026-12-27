from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any

from app import config


def _connect() -> sqlite3.Connection:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = _connect()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                title TEXT,
                problem_text TEXT NOT NULL,
                model TEXT,
                prompt_version TEXT,
                use_kb INTEGER DEFAULT 1,
                output TEXT NOT NULL,
                sources_json TEXT,
                retrieval_json TEXT,
                citation_check_json TEXT,
                latency_ms INTEGER,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER,
                rating INTEGER,
                comment TEXT,
                created_at TEXT,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                title TEXT,
                problem_text TEXT NOT NULL,
                proposal_text TEXT NOT NULL,
                model TEXT,
                prompt_version TEXT,
                use_kb INTEGER DEFAULT 1,
                output TEXT NOT NULL,
                sources_json TEXT,
                citation_check_json TEXT,
                latency_ms INTEGER,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER
            );
            CREATE TABLE IF NOT EXISTS matrices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER,
                created_at TEXT NOT NULL,
                model TEXT,
                matrix_json TEXT NOT NULL,
                latency_ms INTEGER,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER,
                FOREIGN KEY(analysis_id) REFERENCES analyses(id)
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_analysis(
    *,
    title: str,
    problem_text: str,
    model: str,
    prompt_version: str,
    use_kb: bool,
    output: str,
    sources: list[dict[str, Any]],
    retrieval: dict[str, Any],
    citation_check: dict[str, Any],
    latency_ms: int = 0,
    usage: dict[str, Any] | None = None,
) -> int:
    usage = usage or {}
    conn = _connect()
    try:
        cur = conn.execute(
            """
            INSERT INTO analyses
            (created_at, title, problem_text, model, prompt_version, use_kb, output,
             sources_json, retrieval_json, citation_check_json, latency_ms,
             prompt_tokens, completion_tokens, total_tokens)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().astimezone().isoformat(timespec="seconds"),
                title,
                problem_text,
                model,
                prompt_version,
                1 if use_kb else 0,
                output,
                json.dumps(sources, ensure_ascii=False),
                json.dumps(retrieval, ensure_ascii=False),
                json.dumps(citation_check, ensure_ascii=False),
                latency_ms,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def list_analyses(limit: int = 50) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT id, created_at, title, model, use_kb, substr(output, 1, 180) AS preview "
            "FROM analyses ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_analysis(analysis_id: int) -> dict[str, Any] | None:
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        for key in ("sources_json", "retrieval_json", "citation_check_json"):
            try:
                item[key.replace("_json", "")] = json.loads(item.pop(key) or "null")
            except Exception:
                item[key.replace("_json", "")] = None
        item["use_kb"] = bool(item["use_kb"])
        return item
    finally:
        conn.close()


def save_review(
    *,
    title: str,
    problem_text: str,
    proposal_text: str,
    model: str,
    prompt_version: str,
    use_kb: bool,
    output: str,
    sources: list[dict[str, Any]],
    citation_check: dict[str, Any],
    latency_ms: int = 0,
    usage: dict[str, Any] | None = None,
) -> int:
    usage = usage or {}
    conn = _connect()
    try:
        cur = conn.execute(
            """
            INSERT INTO reviews
            (created_at, title, problem_text, proposal_text, model, prompt_version, use_kb,
             output, sources_json, citation_check_json, latency_ms,
             prompt_tokens, completion_tokens, total_tokens)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().astimezone().isoformat(timespec="seconds"),
                title,
                problem_text,
                proposal_text,
                model,
                prompt_version,
                1 if use_kb else 0,
                output,
                json.dumps(sources, ensure_ascii=False),
                json.dumps(citation_check, ensure_ascii=False),
                latency_ms,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def list_reviews(limit: int = 100) -> list[dict[str, Any]]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT id, created_at, title, model, use_kb, substr(output, 1, 180) AS preview "
            "FROM reviews ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_review(review_id: int) -> dict[str, Any] | None:
    conn = _connect()
    try:
        row = conn.execute("SELECT * FROM reviews WHERE id = ?", (review_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        for key in ("sources_json", "citation_check_json"):
            try:
                item[key.replace("_json", "")] = json.loads(item.pop(key) or "null")
            except Exception:
                item[key.replace("_json", "")] = None
        item["use_kb"] = bool(item["use_kb"])
        return item
    finally:
        conn.close()


def save_matrix(
    *,
    analysis_id: int,
    model: str,
    matrix: dict[str, Any],
    latency_ms: int = 0,
    usage: dict[str, Any] | None = None,
) -> int:
    usage = usage or {}
    conn = _connect()
    try:
        cur = conn.execute(
            """
            INSERT INTO matrices
            (analysis_id, created_at, model, matrix_json, latency_ms,
             prompt_tokens, completion_tokens, total_tokens)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                datetime.now().astimezone().isoformat(timespec="seconds"),
                model,
                json.dumps(matrix, ensure_ascii=False),
                latency_ms,
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def get_matrix(analysis_id: int) -> dict[str, Any] | None:
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT * FROM matrices WHERE analysis_id = ? ORDER BY id DESC LIMIT 1",
            (analysis_id,),
        ).fetchone()
        if not row:
            return None
        item = dict(row)
        try:
            item["matrix"] = json.loads(item.pop("matrix_json") or "null")
        except Exception:
            item["matrix"] = None
        return item
    finally:
        conn.close()


init_db()
