"""Интерфейс генеративного слоя (Responder).

TemplateResponder (офлайн, детерминированный) и ClaudeResponder (живой LLM с guardrails)
реализуют этот интерфейс. Для сценарных ответов используются шаблоны; свободные ответы
(pricing) генерируются СТРОГО по базе знаний.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from va.models import Intent


@dataclass
class GenResult:
    """Результат генерации ответа генеративным слоем.

    text     — готовый текст ответа пользователю.
    resolved — True, если вопрос реально решён по базе знаний; False, если
               ответ свёлся к передаче оператору (услуга не найдена / данных нет
               / сработал fail-safe). Движок использует этот признак для метрик
               (см. TD1): pricing-деферал на оператора НЕ засчитывается как решённый.
    """
    text: str
    resolved: bool = True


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
    ) -> GenResult:
        """Возвращает GenResult (текст ответа + признак resolved).

        Для свободных вопросов (pricing) ответ строится ТОЛЬКО по kb; если данных нет —
        честное «не знаю, зову оператора» (guardrail против выдумок) с resolved=False.
        """
        raise NotImplementedError
