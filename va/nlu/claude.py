"""Живой LLM-классификатор намерений через Anthropic Claude SDK.

Часть обязательной сдачи (правка Мартина №1): живой Claude-путь пишется полностью.
Ограничители против выдумок и перерасхода:
  - строгий системный промпт: только фиксированные 6 намерений + JSON;
  - устойчивый парсинг (вырезаем JSON из ответа);
  - fail-safe: ЛЮБАЯ ошибка (нет ключа/сеть/кривой JSON) → FALLBACK confidence=0.0;
  - предохранитель бюджета: классовый счётчик вызовов, при превышении
    cfg.max_llm_calls API не зовём (защита денег).

В тестах реальные сетевые вызовы НЕ делаются (monkeypatch клиента или пустой ключ).
"""
from __future__ import annotations

import json
import re

from va.config import Config
from va.models import Intent, IntentResult
from va.nlu.base import IntentClassifier

_VALID_INTENTS = {i.value for i in Intent}

SYSTEM_PROMPT = """\
Ты — модуль распознавания намерений (NLU) для службы поддержки небольшой компании
(онлайн-запись на услуги, статус заказа, вопросы по ценам).

Классифицируй ПОСЛЕДНЮЮ реплику пользователя СТРОГО в ОДНО из шести намерений:
- "greeting"      — приветствие, светская реплика.
- "booking"       — хочет записаться/забронировать услугу.
- "order_status"  — спрашивает статус/судьбу своего заказа.
- "pricing"       — вопрос о ценах, стоимости, прайсе, услугах.
- "handoff"       — просит живого человека/оператора/менеджера или жалуется.
- "fallback"      — не удалось уверенно отнести ни к одному из выше.

Извлеки сущности, если они явно присутствуют в реплике:
- "service"  — название услуги (напр. стрижка, маникюр, массаж, окрашивание).
- "date"     — дата записи в исходной формулировке (напр. "завтра", "12.08").
- "order_id" — номер заказа (только цифры).

Верни СТРОГО ОДИН JSON-объект и НИЧЕГО больше, без markdown-обёрток, вида:
{"intent": "<одно из шести>", "confidence": <число 0..1>, "entities": {...}}
Где confidence — твоя уверенность в классификации (0..1). entities может быть {}.
"""


class ClaudeIntentClassifier(IntentClassifier):
    """Живой LLM-бэкенд NLU. Fail-safe и с предохранителем бюджета."""

    name = "claude"

    # Классовый счётчик живых вызовов API (общий бюджет на процесс).
    _call_count: int = 0

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._client = None  # ленивая инициализация (не требуем ключ в офлайне)

    # --- бюджет -----------------------------------------------------------------
    @classmethod
    def reset_budget(cls) -> None:
        """Сброс счётчика вызовов (для тестов/переиспользования процесса)."""
        cls._call_count = 0

    def _get_client(self):
        if self._client is None:
            import anthropic  # локальный импорт: офлайн-путь не тянет SDK без нужды

            self._client = anthropic.Anthropic(api_key=self.cfg.anthropic_api_key)
        return self._client

    # --- основной путь ----------------------------------------------------------
    def classify(self, text: str, context: dict | None = None) -> IntentResult:
        # Нет ключа — сразу fail-safe, сеть не трогаем.
        if not self.cfg.anthropic_api_key:
            return IntentResult(Intent.FALLBACK, confidence=0.0, backend="claude")

        # Предохранитель бюджета: превысили лимит — не зовём API.
        if ClaudeIntentClassifier._call_count >= self.cfg.max_llm_calls:
            return IntentResult(Intent.FALLBACK, confidence=0.0, backend="claude")

        try:
            client = self._get_client()
            ClaudeIntentClassifier._call_count += 1
            resp = client.messages.create(
                model=self.cfg.claude_model,
                max_tokens=256,
                temperature=0.0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": (text or "").strip()}],
            )
            raw = self._extract_text(resp)
            return self._parse(raw)
        except Exception:
            # ЛЮБАЯ ошибка (сеть/лимит/кривой ответ) → безопасный FALLBACK.
            return IntentResult(Intent.FALLBACK, confidence=0.0, backend="claude")

    # --- парсинг ответа ---------------------------------------------------------
    @staticmethod
    def _extract_text(resp) -> str:
        """Достаёт текст из ответа SDK (content — список блоков)."""
        parts = []
        for block in getattr(resp, "content", []) or []:
            t = getattr(block, "text", None)
            if t:
                parts.append(t)
        return "".join(parts).strip()

    @staticmethod
    def _parse(raw: str) -> IntentResult:
        """Устойчиво вырезает JSON-объект из ответа и валидирует поля."""
        if not raw:
            return IntentResult(Intent.FALLBACK, confidence=0.0, backend="claude")

        data = None
        # Пытаемся распарсить весь ответ; иначе вырезаем первый {...} блок.
        try:
            data = json.loads(raw)
        except Exception:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                try:
                    data = json.loads(m.group(0))
                except Exception:
                    data = None

        if not isinstance(data, dict):
            return IntentResult(Intent.FALLBACK, confidence=0.0, backend="claude")

        intent_str = str(data.get("intent", "")).strip().lower()
        if intent_str not in _VALID_INTENTS:
            return IntentResult(Intent.FALLBACK, confidence=0.0, backend="claude")
        intent = Intent(intent_str)

        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        entities = data.get("entities", {})
        if not isinstance(entities, dict):
            entities = {}
        # order_id приводим к строке (в KB ключи — строки).
        if "order_id" in entities and entities["order_id"] is not None:
            entities["order_id"] = str(entities["order_id"]).strip()

        return IntentResult(
            intent, confidence=confidence, entities=entities, backend="claude"
        )
