"""Тесты слоя метрик (MetricsStore + format_report).

Покрыто:
- логирование ходов (turns);
- финализация сессий;
- containment считается верно (3 resolved + 1 escalated → 0.75);
- отсутствие деления на ноль на пустой БД (containment == 0.0);
- распределение по намерениям.
"""
from __future__ import annotations

import time

from va.metrics import MetricsStore, format_report
from va.models import Action, Intent, TurnLog


def _make_turn(session_id: str, intent: Intent, user_id: str = "u1") -> TurnLog:
    return TurnLog(
        ts=time.time(),
        user_id=user_id,
        session_id=session_id,
        user_text="текст",
        intent=intent.value,
        confidence=0.9,
        action=Action.ANSWER.value,
        resolved=True,
        escalated=False,
        latency_ms=12,
    )


def test_log_turn_persists_rows(tmp_path):
    store = MetricsStore(str(tmp_path / "m.db"))
    store.log_turn(_make_turn("s1", Intent.PRICING))
    store.log_turn(_make_turn("s1", Intent.BOOKING))
    dist = store.intent_distribution()
    assert dist == {"pricing": 1, "booking": 1}
    store.close()


def test_finalize_and_containment_math(tmp_path):
    """3 resolved + 1 escalated → containment == 0.75."""
    store = MetricsStore(str(tmp_path / "m.db"))
    for i in range(3):
        sid = f"resolved-{i}"
        store.start_session(sid, "u1")
        store.finalize_session(sid, resolved=True, escalated=False)
    store.start_session("esc-0", "u2")
    store.finalize_session("esc-0", resolved=False, escalated=True)

    assert store.total_sessions() == 4
    assert store.resolved_count() == 3
    assert store.escalated_count() == 1
    assert store.containment() == 0.75
    store.close()


def test_finalize_without_explicit_start(tmp_path):
    """finalize_session создаёт запись даже без явного start (upsert)."""
    store = MetricsStore(str(tmp_path / "m.db"))
    store.finalize_session("lonely", resolved=True, escalated=False)
    assert store.total_sessions() == 1
    assert store.resolved_count() == 1
    store.close()


def test_empty_db_no_division_by_zero(tmp_path):
    store = MetricsStore(str(tmp_path / "m.db"))
    assert store.total_sessions() == 0
    assert store.containment() == 0.0  # без ZeroDivisionError
    assert store.intent_distribution() == {}
    store.close()


def test_intent_distribution(tmp_path):
    store = MetricsStore(str(tmp_path / "m.db"))
    store.log_turn(_make_turn("s1", Intent.PRICING))
    store.log_turn(_make_turn("s2", Intent.PRICING))
    store.log_turn(_make_turn("s3", Intent.HANDOFF))
    dist = store.intent_distribution()
    assert dist["pricing"] == 2
    assert dist["handoff"] == 1
    store.close()


def test_format_report_contains_key_figures(tmp_path):
    store = MetricsStore(str(tmp_path / "m.db"))
    for i in range(3):
        store.finalize_session(f"r{i}", resolved=True, escalated=False)
    store.finalize_session("e0", resolved=False, escalated=True)
    store.log_turn(_make_turn("r0", Intent.PRICING))

    report = format_report(store)
    assert "75.0%" in report          # containment
    assert "25.0%" in report          # доля эскалаций
    assert "pricing" in report
    store.close()
