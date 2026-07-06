"""Описания сценариев (flows) диалогового менеджера.

Сценарий (Flow) — декларативное описание слот-филлинга: какие слоты собираем и
в каком порядке, какой вопрос задать по каждому слоту и как валидировать ответ.

Валидатор слота: Callable[[str], Optional[str]] — принимает сырой текст (или
значение из сущностей NLU), возвращает НОРМАЛИЗОВАННОЕ значение слота либо None,
если ввод невалиден (тогда DM засчитывает промах и переспрашивает).

Разбор дат намеренно узкий (правка Мартина R5): только формат ДД.ММ или
«сегодня»/«завтра». Свободный разбор дат в MVP не делаем — это time-sink.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from va import kb
from va.models import Intent

Validator = Callable[[str], Optional[str]]


# --- валидаторы слотов ---

def validate_service(text: str) -> Optional[str]:
    """Услуга валидна, если совпадает (без регистра) с известной из KB."""
    value = text.strip().lower()
    if value in kb.known_services():
        return value
    return None


_DATE_RE = re.compile(r"^(\d{1,2})\.(\d{1,2})$")


def validate_date(text: str) -> Optional[str]:
    """Узкий формат: «сегодня»/«завтра» или ДД.ММ с валидными диапазонами."""
    value = text.strip().lower()
    if value in ("сегодня", "завтра"):
        return value
    m = _DATE_RE.match(value)
    if m:
        day, month = int(m.group(1)), int(m.group(2))
        if 1 <= day <= 31 and 1 <= month <= 12:
            # нормализуем к ДД.ММ
            return f"{day:02d}.{month:02d}"
    return None


def validate_name(text: str) -> Optional[str]:
    """Имя — любая непустая строка (после обрезки пробелов)."""
    value = text.strip()
    return value or None


def validate_order_id(text: str) -> Optional[str]:
    """Формат номера заказа — ТОЛЬКО цифры.

    Существование заказа в KB здесь НЕ проверяется: это отдельная забота DM
    (цифры-но-нет-заказа → «не найден», не-цифры → переспрос номера).
    """
    value = text.strip()
    if value.isdigit():
        return value
    return None


@dataclass
class Flow:
    """Декларативный сценарий слот-филлинга для одного намерения."""
    intent: Intent
    slots: list[str]                 # порядок сбора слотов
    questions: dict[str, str]        # slot -> вопрос-подсказка (рус.)
    validators: dict[str, Validator]  # slot -> валидатор

    def question_for(self, slot: str) -> str:
        return self.questions[slot]

    def validate(self, slot: str, text: str) -> Optional[str]:
        """Нормализованное значение слота или None, если ввод невалиден."""
        return self.validators[slot](text)


# --- конкретные сценарии ---

BOOKING_FLOW = Flow(
    intent=Intent.BOOKING,
    slots=["service", "date", "name"],
    questions={
        "service": (
            "На какую услугу записать? Доступно: "
            + ", ".join(kb.known_services())
            + "."
        ),
        "date": "На какую дату? Укажите в формате ДД.ММ, либо «сегодня»/«завтра».",
        "name": "Как вас зовут?",
    },
    validators={
        "service": validate_service,
        "date": validate_date,
        "name": validate_name,
    },
)

ORDER_STATUS_FLOW = Flow(
    intent=Intent.ORDER_STATUS,
    slots=["order_id"],
    questions={
        "order_id": "Назовите номер заказа (только цифры).",
    },
    validators={
        "order_id": validate_order_id,
    },
)

FLOWS: dict[Intent, Flow] = {
    Intent.BOOKING: BOOKING_FLOW,
    Intent.ORDER_STATUS: ORDER_STATUS_FLOW,
}


def get_flow(intent: Intent) -> Optional[Flow]:
    """Сценарий для намерения или None, если сценарного flow нет."""
    return FLOWS.get(intent)
