"""Человекочитаемый отчёт по метрикам эксплуатации.

format_report(store) — текстовый отчёт: всего диалогов, containment (%),
доля эскалаций (%), распределение по намерениям.
"""
from __future__ import annotations

from va.metrics.store import MetricsStore


def format_report(store: MetricsStore) -> str:
    """Формирует человекочитаемый отчёт по данным MetricsStore."""
    total = store.total_sessions()
    resolved = store.resolved_count()
    escalated = store.escalated_count()
    containment = store.containment()  # доля решённых без оператора

    # Доля эскалаций считается на том же базисе, что и containment
    # (resolved + escalated), чтобы containment% + эскалации% = 100%.
    denom = resolved + escalated
    escalation_share = (escalated / denom) if denom else 0.0

    lines = [
        "=== Метрики диалогового ассистента ===",
        f"Всего диалогов:            {total}",
        f"Решено без оператора:      {resolved}",
        f"Передано оператору:        {escalated}",
        f"Containment (решено сам):  {containment * 100:.1f}%",
        f"Доля эскалаций:            {escalation_share * 100:.1f}%",
        "",
        "Распределение по намерениям:",
    ]

    dist = store.intent_distribution()
    if dist:
        for intent, count in dist.items():
            lines.append(f"  - {intent}: {count}")
    else:
        lines.append("  (нет данных по ходам)")

    return "\n".join(lines)
