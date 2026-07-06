"""NLU-слой: распознавание намерений + извлечение сущностей.

Два сменных бэкенда за одним интерфейсом (IntentClassifier):
  - RuleIntentClassifier  — офлайн, детерминированный, дефолт для тестов/демо;
  - ClaudeIntentClassifier — живой LLM (Claude), бой при наличии ключа.

Фабрика get_classifier(cfg) выбирает бэкенд по cfg.nlu_backend.
"""
from __future__ import annotations

from va.config import Config
from va.nlu.base import IntentClassifier
from va.nlu.claude import ClaudeIntentClassifier
from va.nlu.rules import RuleIntentClassifier

__all__ = [
    "IntentClassifier",
    "RuleIntentClassifier",
    "ClaudeIntentClassifier",
    "get_classifier",
]


def get_classifier(cfg: Config) -> IntentClassifier:
    """Возвращает NLU-бэкенд согласно конфигу.

    "rule"   → RuleIntentClassifier() (офлайн, дефолт)
    "claude" → ClaudeIntentClassifier(cfg) (живой LLM)
    Неизвестное значение → безопасный дефолт rule.
    """
    backend = (cfg.nlu_backend or "rule").strip().lower()
    if backend == "claude":
        return ClaudeIntentClassifier(cfg)
    return RuleIntentClassifier()
