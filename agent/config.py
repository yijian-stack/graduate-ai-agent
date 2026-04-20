from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.local_model import LocalModelConfig

ROOT_DIR = Path(__file__).resolve().parents[1]


def load_env_file(path: Path | None = None) -> None:
    """Load a tiny .env file without adding a runtime dependency."""
    env_path = path or ROOT_DIR / ".env"
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 5
    min_score: float = 0.15


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.1
    timeout_seconds: int = 60

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)


@dataclass(frozen=True)
class GuardrailConfig:
    blocked_keywords: tuple[str, ...] = field(default_factory=tuple)
    offline_topics: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class AgentConfig:
    school_name: str = "本校"
    assistant_name: str = "研究生管理智能问答"
    office_contact: str = "研究生院相关科室"
    system_prompt: str = ""
    direct_system_prompt: str = ""
    answer_mode: str = "auto"
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    local_model: LocalModelConfig = field(default_factory=LocalModelConfig)
    guardrails: GuardrailConfig = field(default_factory=GuardrailConfig)


def _as_tuple(data: Any) -> tuple[str, ...]:
    if not data:
        return tuple()
    if isinstance(data, list):
        return tuple(str(item) for item in data)
    return tuple(str(data).split(","))


def load_config(path: Path | None = None) -> AgentConfig:
    load_env_file()
    config_path = path or ROOT_DIR / "config" / "agent_config.json"
    data: dict[str, Any] = {}
    if config_path.exists():
        data = json.loads(config_path.read_text(encoding="utf-8"))

    retrieval_data = data.get("retrieval", {})
    llm_data = data.get("llm", {})
    local_model_data = data.get("local_model", {})
    guardrail_data = data.get("guardrails", {})

    llm = LLMConfig(
        base_url=os.getenv("LLM_BASE_URL", llm_data.get("base_url", "")).rstrip("/"),
        api_key=os.getenv("LLM_API_KEY", llm_data.get("api_key", "")),
        model=os.getenv("LLM_MODEL", llm_data.get("model", "")),
        temperature=float(os.getenv("LLM_TEMPERATURE", llm_data.get("temperature", 0.1))),
        timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", llm_data.get("timeout_seconds", 60))),
    )

    return AgentConfig(
        school_name=data.get("school_name", "本校"),
        assistant_name=data.get("assistant_name", "研究生管理智能问答"),
        office_contact=data.get("office_contact", "研究生院相关科室"),
        system_prompt=data.get("system_prompt", ""),
        direct_system_prompt=data.get("direct_system_prompt", ""),
        answer_mode=os.getenv("ANSWER_MODE", data.get("answer_mode", "auto")).lower(),
        retrieval=RetrievalConfig(
            top_k=int(retrieval_data.get("top_k", 5)),
            min_score=float(retrieval_data.get("min_score", 0.15)),
        ),
        llm=llm,
        local_model=LocalModelConfig(
            model_name=os.getenv("LOCAL_MODEL_NAME", local_model_data.get("model_name", "")),
            max_new_tokens=int(os.getenv("LOCAL_MODEL_MAX_NEW_TOKENS", local_model_data.get("max_new_tokens", 420))),
            temperature=float(os.getenv("LOCAL_MODEL_TEMPERATURE", local_model_data.get("temperature", 0.2))),
        ),
        guardrails=GuardrailConfig(
            blocked_keywords=_as_tuple(guardrail_data.get("blocked_keywords")),
            offline_topics=_as_tuple(guardrail_data.get("offline_topics")),
        ),
    )
