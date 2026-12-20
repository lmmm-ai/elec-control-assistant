from __future__ import annotations

import base64
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from app import config


class LLMError(RuntimeError):
    pass


def _log(record: dict[str, Any]) -> None:
    config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with config.LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _post(
    messages: list[dict],
    *,
    model: str,
    api_key: str,
    base_url: str,
    temperature: float = 0.0,
    max_tokens: int = 5000,
    timeout: int = 300,
    meta: str = "",
) -> dict[str, Any]:
    started = time.perf_counter()
    record: dict[str, Any] = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "meta": meta,
        "model": model,
        "base_url": base_url,
    }
    try:
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
        record["status"] = response.status_code
        response.raise_for_status()
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        result = {
            "content": content,
            "reasoning_content": message.get("reasoning_content") or "",
            "usage": data.get("usage") or {},
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "request_id": data.get("id"),
            "model": model,
            "finish_reason": choice.get("finish_reason"),
        }
        record.update(
            {
                "latency_ms": result["latency_ms"],
                "usage": result["usage"],
                "content_chars": len(content),
                "finish_reason": result["finish_reason"],
            }
        )
        _log(record)
        return result
    except requests.HTTPError as e:
        body = ""
        try:
            body = e.response.text[:800]
        except Exception:
            pass
        record.update({"status": getattr(e.response, "status_code", None), "error": body, "latency_ms": int((time.perf_counter() - started) * 1000)})
        _log(record)
        raise LLMError(f"模型接口错误：HTTP {record.get('status')}；{body[:300]}") from e
    except Exception as e:
        record.update({"status": "error", "error": f"{type(e).__name__}: {e}", "latency_ms": int((time.perf_counter() - started) * 1000)})
        _log(record)
        raise LLMError(f"模型调用失败：{type(e).__name__}: {e}") from e


def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    meta: str = "",
    temperature: float = 0.0,
    max_tokens: int = 16000,
) -> dict[str, Any]:
    if not config.LLM_API_KEY:
        raise LLMError("未配置 LLM_API_KEY，请检查项目根目录的 .env 文件。")
    return _post(
        messages,
        model=model or config.LLM_MODEL,
        api_key=config.LLM_API_KEY,
        base_url=config.LLM_BASE_URL,
        temperature=temperature,
        max_tokens=max_tokens,
        meta=meta,
    )


def embed_texts(texts: list[str], *, meta: str = "embedding") -> list[list[float]]:
    if not config.LLM_API_KEY:
        raise LLMError("未配置 LLM_API_KEY，无法生成向量。")
    started = time.perf_counter()
    record: dict[str, Any] = {
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "meta": meta,
        "model": config.EMBEDDING_MODEL,
        "base_url": config.LLM_BASE_URL,
    }
    try:
        vectors: list[list[float]] = []
        total_tokens = 0
        # Qianfan's embedding endpoint accepts at most 16 inputs per request.
        for start in range(0, len(texts), 16):
            batch = texts[start : start + 16]
            response = requests.post(
                f"{config.LLM_BASE_URL}/embeddings",
                headers={
                    "Authorization": f"Bearer {config.LLM_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={"model": config.EMBEDDING_MODEL, "input": batch},
                timeout=180,
            )
            response.raise_for_status()
            data = response.json()
            total_tokens += int((data.get("usage") or {}).get("total_tokens") or 0)
            ordered = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
            vectors.extend(x["embedding"] for x in ordered)
        record.update(
            {
                "status": 200,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "usage": {"total_tokens": total_tokens},
                "items": len(vectors),
            }
        )
        _log(record)
        return vectors
    except Exception as e:
        record.update(
            {
                "status": "error",
                "error": f"{type(e).__name__}: {e}",
                "latency_ms": int((time.perf_counter() - started) * 1000),
            }
        )
        _log(record)
        raise LLMError(f"向量接口调用失败：{type(e).__name__}: {e}") from e


OCR_PROMPT = (
    "你是 OCR 转写器。逐字转写图片中的中文赛题内容，保留标题、要求、表格数据、数字、"
    "单位、公式和图中文字。不要总结。看不清的字用[不清]标记。"
)


def ocr_image(image_bytes: bytes, mime: str = "image/png", meta: str = "ocr") -> dict[str, Any]:
    if not config.VISION_API_KEY:
        raise LLMError("未配置视觉模型 API key，无法识别图片。")
    data = "data:" + mime + ";base64," + base64.b64encode(image_bytes).decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": OCR_PROMPT},
                {"type": "image_url", "image_url": {"url": data}},
            ],
        }
    ]
    return _post(
        messages,
        model=config.VISION_MODEL,
        api_key=config.VISION_API_KEY,
        base_url=config.VISION_BASE_URL,
        temperature=0.0,
        max_tokens=2200,
        meta=meta,
    )
