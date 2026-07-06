"""Сквозные (end-to-end) тесты движка: полный диалог через все слои офлайн.

Проверяем связку NLU → Dialog Manager → LLM → Metrics целиком, плюс метрики.
"""
from __future__ import annotations

import os

import pytest

from va.config import Config
from va.engine import Engine


@pytest.fixture()
def engine(tmp_path):
    cfg = Config(nlu_backend="rule", llm_backend="template", db_path=str(tmp_path / "m.db"))
    return Engine(cfg)


def test_full_booking_flow_resolved(engine):
    e = engine
    assert "здрав" in e.process_turn("u1", "привет").text.lower()
    r = e.process_turn("u1", "хочу записаться")
    assert r.action.value in ("ask_slot", "clarify")
    e.process_turn("u1", "стрижка")
    e.process_turn("u1", "12.07")
    e.process_turn("u1", "Иван")
    final = e.process_turn("u1", "да")
    assert final.resolved is True
    assert final.escalated is False


def test_pricing_grounded(engine):
    r = engine.process_turn("u2", "сколько стоит массаж")
    assert "3000" in r.text  # цена из KB, не выдумана
    assert r.resolved is True


def test_pricing_unknown_no_fabrication(engine):
    r = engine.process_turn("u2", "сколько стоит полёт на луну")
    # не должно быть выдуманной цены; ведёт к оператору/честному «нет»
    assert "оператор" in r.text.lower() or "не наш" in r.text.lower() or "не нашёл" in r.text.lower()


def test_order_status_known(engine):
    r = engine.process_turn("u3", "статус заказа 1002")
    assert "готов" in r.text.lower()
    assert r.resolved is True


def test_handoff_escalates(engine):
    r = engine.process_turn("u4", "позовите оператора")
    assert r.escalated is True


def test_two_misses_escalate(engine):
    e = engine
    r1 = e.process_turn("u5", "асдфгыв")
    assert r1.escalated is False  # первый промах → уточнение
    r2 = e.process_turn("u5", "йцукенг")
    assert r2.escalated is True   # второй промах → эскалация


def test_cancel_resets_flow(engine):
    e = engine
    e.process_turn("u6", "хочу записаться")
    e.process_turn("u6", "стрижка")
    r = e.process_turn("u6", "отмена")
    assert r.action.value == "cancel"
    # после отмены новый booking стартует с чистого листа
    e.process_turn("u6", "хочу записаться")
    assert e._states["u6"].active_intent is not None


def test_session_isolation_between_users(engine):
    e = engine
    e.process_turn("A", "хочу записаться")
    e.process_turn("A", "стрижка")
    e.process_turn("B", "хочу записаться")
    e.process_turn("B", "массаж")
    assert e._states["A"].slots.get("service") != e._states["B"].slots.get("service")


def test_metrics_containment(tmp_path):
    cfg = Config(nlu_backend="rule", llm_backend="template", db_path=str(tmp_path / "m.db"))
    e = Engine(cfg)
    # 1 resolved (pricing) + 1 escalated (handoff)
    e.process_turn("x", "сколько стоит массаж")
    e.process_turn("y", "позовите оператора")
    c = e.metrics.containment()
    # 1 решён (pricing) + 1 эскалация (handoff) → containment = 0.5
    assert c == pytest.approx(0.5)
