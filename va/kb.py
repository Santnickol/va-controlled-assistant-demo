"""Мок-база знаний демо-компании: услуги, цены, «заказы».

В реальном проде это была бы CRM/БД. Для демо — статические данные. LLM-слой
отвечает на свободные вопросы СТРОГО по этой базе (grounding против выдумок).
"""
from __future__ import annotations

# Услуги и цены компании (демо: студия/сервис)
SERVICES = {
    "стрижка": {"price": 1500, "duration_min": 45},
    "маникюр": {"price": 2000, "duration_min": 60},
    "массаж": {"price": 3000, "duration_min": 90},
    "окрашивание": {"price": 4500, "duration_min": 120},
}

# «Заказы» для сценария order_status (номер -> статус)
ORDERS = {
    "1001": "в обработке",
    "1002": "готов к выдаче",
    "1003": "выполнен",
    "2050": "ожидает оплаты",
}


def kb_text() -> str:
    """База знаний в текстовом виде — передаётся LLM как единственный источник правды."""
    lines = ["Услуги и цены компании (рубли):"]
    for name, info in SERVICES.items():
        lines.append(f"- {name}: {info['price']} руб., длительность {info['duration_min']} мин.")
    lines.append("")
    lines.append("Компания работает ежедневно 10:00–20:00. Запись по телефону или через бота.")
    lines.append("Оплата: наличные, карта. Отмена записи — не позже чем за 2 часа.")
    return "\n".join(lines)


def known_services() -> list[str]:
    return list(SERVICES.keys())


def match_service(text: str) -> str | None:
    """Ищет известную услугу в тексте с учётом простых словоформ (падежей).

    Сначала пробует прямое вхождение имени услуги, затем усечённую основу
    (stem), чтобы ловить винительный/родительный падежи: «стрижкУ» → «стрижка».
    Общий помощник для NLU (rules) и генеративного слоя (template).
    """
    low = (text or "").lower()
    for svc in SERVICES:
        if svc in low:
            return svc
        stem = svc[: max(4, len(svc) - 2)]
        if stem in low:
            return svc
    return None


def order_status(order_id: str) -> str | None:
    return ORDERS.get(order_id.strip())
