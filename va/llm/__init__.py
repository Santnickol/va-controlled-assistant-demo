"""Генеративный слой (Responder): фабрика бэкендов + экспорт классов.

- "template" → TemplateResponder (офлайн, дефолт, детерминированный)
- "claude"   → ClaudeResponder (живой LLM с guardrails)
"""
from __future__ import annotations

from va.config import Config
from va.llm.base import Responder
from va.llm.claude import ClaudeResponder
from va.llm.template import TemplateResponder

__all__ = [
    "Responder",
    "TemplateResponder",
    "ClaudeResponder",
    "get_responder",
]


def get_responder(cfg: Config) -> Responder:
    """Фабрика: по cfg.llm_backend возвращает нужный Responder.

    Неизвестный бэкенд → безопасный офлайн-дефолт (TemplateResponder).
    """
    backend = (cfg.llm_backend or "template").strip().lower()
    if backend == "claude":
        return ClaudeResponder(cfg)
    return TemplateResponder()
