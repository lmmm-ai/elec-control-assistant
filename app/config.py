from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _setting(name: str, default: str = "") -> str:
    """Read a setting from env first, then Streamlit Cloud secrets."""

    value = os.getenv(name)
    if value is not None and value.strip():
        return value.strip()
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return default


def _split_models(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


LLM_API_KEY = _setting("LLM_API_KEY")
LLM_BASE_URL = _setting("LLM_BASE_URL", "https://qianfan.baidubce.com/v2").rstrip("/")
LLM_MODEL = _setting("LLM_MODEL", "deepseek-v4.1-flash-1214")

VISION_API_KEY = _setting("VISION_API_KEY") or LLM_API_KEY
VISION_BASE_URL = (_setting("VISION_BASE_URL") or LLM_BASE_URL).rstrip("/")
VISION_MODEL = _setting("VISION_MODEL", "qwen3.5-35b-a3b")

EMBEDDING_MODEL = _setting("EMBEDDING_MODEL", "bge-large-zh")

APP_TITLE = _setting("APP_TITLE", "电赛控制类赛题分析与控制方案选型助手")

MODEL_OPTIONS = _split_models(_setting("MODEL_OPTIONS")) or [
    LLM_MODEL,
    "deepseek-v4-pro",
    "ernie-5.1",
    "glm-5.4",
]
MODEL_OPTIONS = list(dict.fromkeys(MODEL_OPTIONS))

KB_DIR = ROOT / "knowledge_base"
DATA_DIR = ROOT / "data"
EXPERIMENT_DIR = ROOT / "experiments"
LOG_FILE = EXPERIMENT_DIR / "logs" / "llm_calls.jsonl"
DB_PATH = DATA_DIR / "app.db"


def is_configured() -> bool:
    return bool(LLM_API_KEY and LLM_BASE_URL and LLM_MODEL)
