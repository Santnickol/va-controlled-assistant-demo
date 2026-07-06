"""Интерфейс генеративного слоя (Responder).

TemplateResponder (офлайн, детерминированный) и ClaudeResponder (живой LLM с guardrails)
реализуют этот интерфейс. Для сценарных ответов используются шаблоны; свободные ответы
(pricing) генерируются СТРОГО по базе знаний.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from va.models import Intent


class Responder(ABC):
    """Формирует текст ответа пользователю."""

    name: str = "base"

    @abstractmethod
    def generate(
        self,
        intent: Intent,
        slots: dict,
        kb: str,
        user_text: str,
        context: dict | None = None,
    ) -> str:
        """Возвращает готовый текст ответа.

        Для свободных вопросов (pricing) ответ строится ТОЛЬКО по kb; если данных нет —
        честное «не знаю, зову оператора» (guardrail против выдумок).
        """
        raise NotImplementedError
