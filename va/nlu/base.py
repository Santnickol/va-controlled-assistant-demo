"""Интерфейс распознавателя намерений (NLU).

Два бэкенда реализуют этот интерфейс: RuleIntentClassifier (офлайн, детерминированный)
и ClaudeIntentClassifier (живой LLM). Ядро зависит только от абстракции.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from va.models import IntentResult


class IntentClassifier(ABC):
    """Определяет намерение пользователя и извлекает сущности."""

    name: str = "base"

    @abstractmethod
    def classify(self, text: str, context: dict | None = None) -> IntentResult:
        """text — реплика пользователя. context — доп. контекст (напр. активный сценарий).

        Возвращает IntentResult{intent, confidence, entities, backend}.
        """
        raise NotImplementedError
