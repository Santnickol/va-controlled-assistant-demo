"""Детерминированный офлайн-классификатор намерений на ключевых словах/паттернах.

Работает без ключа и без денег — дефолт для тестов и офлайн-демо. Регистронезависим,
stateless (context можно принимать, но решение опирается на слова реплики).

Принцип: считаем «сигналы» (совпавшие ключевые слова/паттерны) на каждое из 5
содержательных намерений, выбираем сильнейшее. Нет ни одного сигнала → FALLBACK с
низкой уверенностью. Сущности (service/date/order_id) извлекаем узкими правилами
(правка Мартина R5 — сложный разбор дат НЕ делаем).
"""
from __future__ import annotations

import re

from va.kb import known_services
from va.models import Intent, IntentResult
from va.nlu.base import IntentClassifier

# --- словари ключевых слов по намерениям ---------------------------------------
# Подобраны узко, чтобы не пересекались между классами.

_GREETING_KW = (
    "привет", "здравствуй", "здравствуйте", "добрый день", "доброе утро",
    "добрый вечер", "здорово", "приветствую", "хай", "hello", "hi",
)

_BOOKING_KW = (
    "записаться", "запишите", "запиши", "записать", "запись", "записи",
    "хочу на", "хочу записаться", "забронировать", "бронь", "забронируй",
    "хочу прийти", "можно записаться", "хочу к вам",
)

_ORDER_KW = (
    "заказ", "заказа", "заказу", "статус", "где мой", "готов ли",
    "отслеживание", "трек", "трекинг",
)

_PRICING_KW = (
    "сколько стоит", "стоит", "цена", "цены", "стоимость", "прайс",
    "почём", "почем", "сколько за", "по чем", "расценки", "тариф",
    "сколько будет стоить", "какая цена",
)

_HANDOFF_KW = (
    "оператор", "оператора", "человек", "человека", "менеджер", "менеджера",
    "жалоба", "жалобу", "жаловаться", "позовите", "позови", "соедините",
    "соедини", "живой человек", "живого человека", "поддержк", "сотрудник",
)

# Даты: узкий формат (правка Мартина R5) — ДД.ММ, «сегодня», «завтра».
_DATE_DDMM = re.compile(r"\b([0-3]?\d)[.\-/]([0-1]?\d)\b")
_ORDER_DIGITS = re.compile(r"\b(\d{3,})\b")


def _count_hits(text: str, keywords) -> int:
    return sum(1 for kw in keywords if kw in text)


def _extract_service(text: str) -> str | None:
    """Ищет имя услуги из KB в тексте (с учётом простых словоформ)."""
    for svc in known_services():
        # прямое вхождение
        if svc in text:
            return svc
        # усечённая основа (стриж, маникюр, масс, окраш) — ловит падежи
        stem = svc[: max(4, len(svc) - 2)]
        if stem in text:
            return svc
    return None


def _extract_date(text: str) -> str | None:
    """Узкий разбор даты: 'сегодня' | 'завтра' | ДД.ММ. Иначе None."""
    if "послезавтра" in text:
        return "послезавтра"
    if "сегодня" in text:
        return "сегодня"
    if "завтра" in text:
        return "завтра"
    m = _DATE_DDMM.search(text)
    if m:
        day = int(m.group(1))
        month = int(m.group(2))
        if 1 <= day <= 31 and 1 <= month <= 12:
            return f"{day:02d}.{month:02d}"
    return None


def _extract_order_id(text: str) -> str | None:
    m = _ORDER_DIGITS.search(text)
    return m.group(1) if m else None


class RuleIntentClassifier(IntentClassifier):
    """Офлайн-классификатор на правилах. Детерминированный, stateless, без сети."""

    name = "rule"

    def classify(self, text: str, context: dict | None = None) -> IntentResult:
        raw = (text or "").strip()
        low = raw.lower()

        if not low:
            return IntentResult(Intent.FALLBACK, confidence=0.3, backend="rule")

        service = _extract_service(low)
        date = _extract_date(low)
        order_id = _extract_order_id(low)

        # --- собираем «силу» сигнала на каждое намерение ---
        greeting_hits = _count_hits(low, _GREETING_KW)
        booking_hits = _count_hits(low, _BOOKING_KW)
        order_hits = _count_hits(low, _ORDER_KW)
        pricing_hits = _count_hits(low, _PRICING_KW)
        handoff_hits = _count_hits(low, _HANDOFF_KW)

        # Услуга без явного booking-слова, но с датой — тоже намёк на запись.
        if service and date and booking_hits == 0:
            booking_hits += 1

        scores: dict[Intent, float] = {
            Intent.GREETING: float(greeting_hits),
            Intent.BOOKING: float(booking_hits),
            Intent.ORDER_STATUS: float(order_hits),
            Intent.PRICING: float(pricing_hits),
            Intent.HANDOFF: float(handoff_hits),
        }

        # --- разрешение неоднозначностей (узкие приоритеты) ---
        # "сколько стоит записаться на стрижку" → это про цену, не про запись.
        if pricing_hits > 0 and booking_hits > 0:
            scores[Intent.PRICING] += 0.5
        # "статус заказа" с цифрами — усиливаем order_status.
        if order_hits > 0 and order_id:
            scores[Intent.ORDER_STATUS] += 0.5
        # handoff (жалоба/оператор) — приоритетнее booking, если оба всплыли.
        if handoff_hits > 0:
            scores[Intent.HANDOFF] += 0.3

        best_intent = max(scores, key=lambda k: scores[k])
        best_score = scores[best_intent]

        if best_score <= 0:
            return IntentResult(Intent.FALLBACK, confidence=0.3, backend="rule")

        # --- уверенность: сильное совпадение → 0.85..0.95 ---
        # 1 сигнал → 0.85, каждый доп. сигнал +0.05 (капом 0.95).
        confidence = min(0.95, 0.85 + 0.05 * (best_score - 1))
        confidence = round(confidence, 3)

        entities: dict = {}
        if best_intent is Intent.BOOKING:
            if service:
                entities["service"] = service
            if date:
                entities["date"] = date
        elif best_intent is Intent.ORDER_STATUS:
            if order_id:
                entities["order_id"] = order_id

        return IntentResult(
            best_intent, confidence=confidence, entities=entities, backend="rule"
        )
