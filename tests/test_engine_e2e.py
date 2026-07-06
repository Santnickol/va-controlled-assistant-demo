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


def test_miss_count_does_not_leak_across_sessions(engine):
    """PRAVKA 1: после завершённой сессии остаточный miss_count НЕ должен
    вызывать ложную мгновенную эскалацию в новой сессии."""
    e = engine
    # непонятное сообщение → первый промах (miss=1), сессия НЕ завершена
    r1 = e.process_turn("z1", "асдфгыв непонятно")
    assert r1.escalated is False
    # решаемый вопрос → resolved, сессия ротируется
    r2 = e.process_turn("z1", "сколько стоит массаж")
    assert r2.resolved is True
    # ОДНО непонятное в НОВОЙ сессии → это уточнение, НЕ эскалация
    r3 = e.process_turn("z1", "снова непонятно")
    assert r3.escalated is False
    assert r3.action.value == "clarify"
    assert e._states["z1"].miss_count == 1  # счётчик стартовал с нуля


def test_pricing_deferral_not_resolved(tmp_path):
    """PRAVKA 2 (TD1): pricing-деферал на оператора НЕ считается решённым —
    containment это учитывает (сессия уходит в escalated, не resolved)."""
    cfg = Config(nlu_backend="rule", llm_backend="template", db_path=str(tmp_path / "m.db"))
    e = Engine(cfg)
    r = e.process_turn("d1", "сколько стоит полёт на луну")
    assert r.resolved is False          # услуги нет в KB → не решено
    assert r.escalated is True          # по смыслу ушёл к оператору
    # метрика: сессия НЕ засчитана как resolved
    assert e.metrics.resolved_count() == 0
    assert e.metrics.escalated_count() == 1
    assert e.metrics.containment() == pytest.approx(0.0)


def test_state_persists_across_restart(tmp_path):
    """ФИКС 1: активная запись переживает перезапуск процесса.

    Первый Engine доводит booking до подтверждения, затем СОЗДАЁМ НОВЫЙ Engine
    на ТОЙ ЖЕ БД (эмуляция рестарта) — и «да» завершает запись, а не падает в
    пустой движок.
    """
    db = str(tmp_path / "persist.db")
    cfg = Config(nlu_backend="rule", llm_backend="template", db_path=db)

    e1 = Engine(cfg)
    e1.process_turn("p1", "хочу записаться")
    e1.process_turn("p1", "стрижка")
    e1.process_turn("p1", "12.07")
    e1.process_turn("p1", "Иван")
    assert e1._states["p1"].awaiting_confirm is True  # ждём «да/нет»

    # «Перезапуск»: новый движок на той же БД, состояния в памяти нет.
    e2 = Engine(cfg)
    assert "p1" not in e2._states
    final = e2.process_turn("p1", "да")
    assert final.resolved is True
    assert final.escalated is False
    assert "Готово" in final.text


def test_order_status_unknown_number_not_found(engine):
    """ФИКС 3: несуществующий номер (цифры) → «не найден», resolved, без переспроса."""
    r = engine.process_turn("o1", "статус заказа 9999")
    assert "не найден" in r.text.lower()
    assert "9999" in r.text
    assert r.resolved is True


def test_order_status_non_digits_reprompts(engine):
    """ФИКС 3: не-цифры в ответе на вопрос номера → переспрос номера."""
    engine.process_turn("o2", "какой статус заказа")  # старт сценария, спрашивает номер
    r = engine.process_turn("o2", "abc")
    assert r.resolved is False
    assert "номер" in r.text.lower()


def test_corrupt_persisted_state_recovers(tmp_path):
    """Poison-pill: битый снимок состояния в БД НЕ должен ронять ходы юзера —
    движок чистит запись и продолжает со свежего состояния."""
    dbp = str(tmp_path / "m.db")
    cfg = Config(nlu_backend="rule", llm_backend="template", db_path=dbp)
    e = Engine(cfg)
    e.process_turn("z", "привет")  # создаст запись состояния
    e.metrics.conn.execute(
        "UPDATE dialog_state SET state_json=? WHERE user_id=?", ("{битый!json", "z")
    )
    e.metrics.conn.commit()
    # новый движок (эмуляция рестарта) — не должен упасть на битой строке
    e2 = Engine(cfg)
    r = e2.process_turn("z", "сколько стоит массаж")
    assert "3000" in r.text  # работает, восстановился со свежего состояния


def test_metrics_containment(tmp_path):
    cfg = Config(nlu_backend="rule", llm_backend="template", db_path=str(tmp_path / "m.db"))
    e = Engine(cfg)
    # 1 resolved (pricing) + 1 escalated (handoff)
    e.process_turn("x", "сколько стоит массаж")
    e.process_turn("y", "позовите оператора")
    c = e.metrics.containment()
    # 1 решён (pricing) + 1 эскалация (handoff) → containment = 0.5
    assert c == pytest.approx(0.5)
