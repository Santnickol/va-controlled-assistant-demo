"""Конфигурация ядра. Всё через переменные окружения с безопасными дефолтами.

Секреты (ANTHROPIC_API_KEY) читаются ТОЛЬКО из окружения, в код/git не попадают.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Config:
    # --- выбор бэкендов ---
    # nlu_backend: "rule" (офлайн, дефолт) | "claude" (живой)
    nlu_backend: str = "rule"
    # llm_backend: "template" (офлайн, дефолт) | "claude" (живой)
    llm_backend: str = "template"

    # --- NLU ---
    confidence_threshold: float = 0.55  # ниже — считаем непонятым (fallback)

    # --- диалог/эскалация ---
    max_misses: int = 2  # столько промахов подряд → эскалация на оператора

    # --- Claude (живой путь) ---
    anthropic_api_key: str = ""
    claude_model: str = "claude-haiku-4-5-20251001"  # дешёвая модель для демо
    # жёсткий предохранитель: максимум живых вызовов за процесс (защита бюджета)
    max_llm_calls: int = 300

    # --- метрики ---
    db_path: str = "va_metrics.db"

    @staticmethod
    def from_env() -> "Config":
        return Config(
            nlu_backend=os.getenv("VA_NLU_BACKEND", "rule").strip().lower(),
            llm_backend=os.getenv("VA_LLM_BACKEND", "template").strip().lower(),
            confidence_threshold=float(os.getenv("VA_CONFIDENCE_THRESHOLD", "0.55")),
            max_misses=int(os.getenv("VA_MAX_MISSES", "2")),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            claude_model=os.getenv("VA_CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
            max_llm_calls=int(os.getenv("VA_MAX_LLM_CALLS", "300")),
            db_path=os.getenv("VA_DB_PATH", "va_metrics.db"),
        )
