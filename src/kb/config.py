"""Application configuration loaded from .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_GLM_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
DEFAULT_GLM_MODEL = "glm-4.6"


@dataclass(frozen=True)
class Settings:
    glm_api_key: str
    glm_base_url: str
    glm_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int


def load_settings(env_file: Path | None = None) -> Settings:
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)

    api_key = (os.getenv("GLM_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "GLM_API_KEY is not set. Copy .env.example to .env and fill in "
            "your key from https://open.bigmodel.cn/."
        )

    return Settings(
        glm_api_key=api_key,
        glm_base_url=(os.getenv("GLM_BASE_URL") or DEFAULT_GLM_BASE_URL).strip(),
        glm_model=(os.getenv("GLM_MODEL") or DEFAULT_GLM_MODEL).strip(),
        chunk_size=max(100, int(os.getenv("CHUNK_SIZE") or 600)),
        chunk_overlap=max(0, int(os.getenv("CHUNK_OVERLAP") or 100)),
        top_k=max(1, int(os.getenv("TOP_K") or 5)),
    )
