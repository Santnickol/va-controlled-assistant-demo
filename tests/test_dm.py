"""Тесты диалогового менеджера: слот-филлинг, ветвление, отмена, изоляция сессий.

IntentResult строим вручную — DM не зависит от NLU.
"""
from __future__ import annotations

import pytest

from va.config import Config
from va.dm.manager import DialogManager
from va.models import Action, DialogState, Intent, IntentResult


def ir(intent: Intent, conf: float = 0.9, **entities) -> IntentResult:
    return IntentResult(intent=intent, confidence=conf, entities=dict(entities))


@pytest.fixture
def cfg() -> Config:
    return Config()  # confidence_threshold=0.55, max_misses=2


@pytest.fixture
def dm() -> DialogManager:
    return DialogManager()


@pytest.fixture
def state() -> DialogState:
    return DialogState(user_id="u1")


# --- booking полный happy path ---

def test_booking_full_flow_to_resolved(dm, state, cfg):
    # старт booking, слотов в сущностях нет → спрашиваем услугу
    d = dm.handle(state, ir(Intent.BOOKING), "хочу записаться", cfg)
    assert d.action == Action.ASK_SLOT
    assert state.active_intent == Intent.BOOKING
    assert state.pending_slot == "service"

    # услуга
    d = dm.handle(state, ir(Intent.BOOKING, conf=0.3), "стрижка", cfg)
    assert d.action == Action.ASK_SLOT
    assert state.slots["service"] == "стрижка"
    assert state.pending_slot == "date"

    # дата
    d = dm.handle(state, ir(Intent.BOOKING, conf=0.3), "10.07", cfg)
    assert d.action == Action.ASK_SLOT
    assert state.slots["date"] == "10.07"
    assert state.pending_slot == "name"

    # имя → все слоты собраны → подтверждение
    d = dm.handle(state, ir(Intent.BOOKING, conf=0.3), "Иван", cfg)
    assert d.action == Action.ASK_SLOT
    assert state.awaiting_confirm is True
    assert state.slots["name"] == "Иван"

    # подтверждение «да» → COMPLETE resolved
    d = dm.handle(state, ir(Intent.BOOKING, conf=0.3), "да", cfg)
    assert d.action == Action.COMPLETE
    assert d.resolved is True
    assert d.intent == Intent.BOOKING
    # сценарий сброшен
    assert state.active_intent is None
    assert state.slots == {}
    assert state.finished is True


def test_booking_prefill_from_entities(dm, state, cfg):
    # услуга и дата уже пришли из сущностей → спрашиваем только имя
    d = dm.handle(
        state, ir(Intent.BOOKING, service="маникюр", date="12.08"), "запиши", cfg
    )
    assert d.action == Action.ASK_SLOT
    assert state.pending_slot == "name"
    assert state.slots["service"] == "маникюр"
    assert state.slots["date"] == "12.08"


def test_booking_confirm_no_resets(dm, state, cfg):
    dm.handle(state, ir(Intent.BOOKING), "запись", cfg)
    dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "массаж", cfg)
    dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "сегодня", cfg)
    dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "Пётр", cfg)
    assert state.awaiting_confirm is True

    d = dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "нет", cfg)
    assert d.action == Action.CANCEL
    assert state.active_intent is None
    assert state.slots == {}
    assert state.awaiting_confirm is False


# --- невалидные слоты → уточнение ---

def test_invalid_service_clarifies(dm, state, cfg):
    dm.handle(state, ir(Intent.BOOKING), "запись", cfg)
    d = dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "полёт на луну", cfg)
    assert d.action == Action.CLARIFY
    assert state.pending_slot == "service"  # остались на том же слоте
    assert "service" not in state.slots
    assert state.miss_count == 1


def test_invalid_date_clarifies(dm, state, cfg):
    dm.handle(state, ir(Intent.BOOKING), "запись", cfg)
    dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "стрижка", cfg)
    d = dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "как-нибудь потом", cfg)
    assert d.action == Action.CLARIFY
    assert state.pending_slot == "date"
    assert "date" not in state.slots


def test_valid_date_formats(dm, cfg):
    for raw, expected in [("сегодня", "сегодня"), ("завтра", "завтра"),
                          ("5.3", "05.03"), ("10.07", "10.07")]:
        st = DialogState(user_id="x")
        dm.handle(st, ir(Intent.BOOKING), "запись", cfg)
        dm.handle(st, ir(Intent.FALLBACK, conf=0.1), "маникюр", cfg)
        dm.handle(st, ir(Intent.FALLBACK, conf=0.1), raw, cfg)
        assert st.slots["date"] == expected


# --- order_status ---

def test_order_status_immediate_from_entity(dm, state, cfg):
    d = dm.handle(state, ir(Intent.ORDER_STATUS, order_id="1001"), "статус 1001", cfg)
    assert d.action == Action.ANSWER
    assert d.resolved is True
    assert "в обработке" in d.reply_text
    assert state.active_intent is None  # сценарий не заводился


def test_order_status_via_slot(dm, state, cfg):
    d = dm.handle(state, ir(Intent.ORDER_STATUS), "какой статус заказа", cfg)
    assert d.action == Action.ASK_SLOT
    assert state.active_intent == Intent.ORDER_STATUS
    assert state.pending_slot == "order_id"

    d = dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "1002", cfg)
    assert d.action == Action.ANSWER
    assert d.resolved is True
    assert "готов к выдаче" in d.reply_text
    assert state.active_intent is None


def test_order_status_digits_but_missing_says_not_found(dm, state, cfg):
    # цифры, но заказа нет в базе → прямой ответ «не найден» + сценарий закрыт.
    dm.handle(state, ir(Intent.ORDER_STATUS), "статус заказа", cfg)
    d = dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "9999", cfg)
    assert d.action == Action.ANSWER
    assert d.resolved is True
    assert "не найден" in d.reply_text and "9999" in d.reply_text
    assert state.active_intent is None


def test_order_status_immediate_missing_says_not_found(dm, state, cfg):
    # мгновенный путь (номер в сущностях), заказа нет → «не найден», resolved.
    d = dm.handle(state, ir(Intent.ORDER_STATUS, order_id="9999"), "статус 9999", cfg)
    assert d.action == Action.ANSWER
    assert d.resolved is True
    assert "не найден" in d.reply_text and "9999" in d.reply_text
    assert state.active_intent is None  # сценарий не заводился


def test_order_status_non_digits_reprompts(dm, state, cfg):
    # НЕ цифры в ответе на вопрос номера → переспрос номера (только цифры).
    dm.handle(state, ir(Intent.ORDER_STATUS), "статус заказа", cfg)
    d = dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "abc", cfg)
    assert d.action == Action.CLARIFY
    assert state.pending_slot == "order_id"
    assert "номер" in d.reply_text.lower()


# --- greeting / pricing ---

def test_greeting(dm, state, cfg):
    d = dm.handle(state, ir(Intent.GREETING), "привет", cfg)
    assert d.action == Action.ANSWER
    assert d.resolved is False
    assert d.intent == Intent.GREETING
    assert "Здравствуйте" in d.reply_text


def test_pricing_needs_generation(dm, state, cfg):
    d = dm.handle(state, ir(Intent.PRICING), "сколько стоит массаж?", cfg)
    assert d.action == Action.ANSWER
    assert d.intent == Intent.PRICING
    assert d.needs_generation is True
    # PRAVKA 2 (TD1): DM больше НЕ хардкодит resolved — он определится по
    # результату генерации (GenResult.resolved) уже в движке.
    assert d.resolved is False
    assert d.gen_slots["user_text"] == "сколько стоит массаж?"


# --- глобальная отмена ---

def test_global_cancel_mid_booking(dm, state, cfg):
    dm.handle(state, ir(Intent.BOOKING), "запись", cfg)
    dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "стрижка", cfg)
    assert state.active_intent == Intent.BOOKING

    d = dm.handle(state, ir(Intent.FALLBACK, conf=0.1), "отмена", cfg)
    assert d.action == Action.CANCEL
    assert state.active_intent is None
    assert state.slots == {}
    assert state.miss_count == 0


@pytest.mark.parametrize("word", ["отмена", "стоп", "/cancel", "cancel", "  Стоп  "])
def test_cancel_words(dm, cfg, word):
    st = DialogState(user_id="c")
    st.active_intent = Intent.BOOKING
    st.slots = {"service": "массаж"}
    d = dm.handle(st, ir(Intent.FALLBACK, conf=0.1), word, cfg)
    assert d.action == Action.CANCEL
    assert st.active_intent is None


# --- handoff → эскалация ---

def test_handoff_escalates(dm, state, cfg):
    d = dm.handle(state, ir(Intent.HANDOFF), "позовите человека", cfg)
    assert d.action == Action.ESCALATE
    assert d.escalated is True
    assert state.finished is True


# --- изоляция сессий (два независимых state вперемешку) ---

def test_session_isolation_interleaved(dm, cfg):
    a = DialogState(user_id="A")
    b = DialogState(user_id="B")

    # оба стартуют booking
    dm.handle(a, ir(Intent.BOOKING), "запись", cfg)
    dm.handle(b, ir(Intent.BOOKING), "запись", cfg)

    # услуги — разные, вперемешку
    dm.handle(a, ir(Intent.FALLBACK, conf=0.1), "маникюр", cfg)
    dm.handle(b, ir(Intent.FALLBACK, conf=0.1), "массаж", cfg)
    assert a.slots["service"] == "маникюр"
    assert b.slots["service"] == "массаж"

    # B делает промах по дате — не должен затронуть A
    dm.handle(a, ir(Intent.FALLBACK, conf=0.1), "сегодня", cfg)
    dm.handle(b, ir(Intent.FALLBACK, conf=0.1), "ерунда", cfg)
    assert a.slots["date"] == "сегодня"
    assert "date" not in b.slots
    assert a.miss_count == 0
    assert b.miss_count == 1

    # завершаем A полностью, B ещё на дате
    dm.handle(a, ir(Intent.FALLBACK, conf=0.1), "Анна", cfg)
    da = dm.handle(a, ir(Intent.FALLBACK, conf=0.1), "да", cfg)
    assert da.action == Action.COMPLETE
    assert "маникюр" in da.reply_text and "Анна" in da.reply_text
    assert a.active_intent is None

    # B по-прежнему живой и независимый
    assert b.active_intent == Intent.BOOKING
    assert b.slots == {"service": "массаж"}
    assert b.pending_slot == "date"

    # добиваем B — его данные не смешались с A
    dm.handle(b, ir(Intent.FALLBACK, conf=0.1), "завтра", cfg)
    dm.handle(b, ir(Intent.FALLBACK, conf=0.1), "Борис", cfg)
    db = dm.handle(b, ir(Intent.FALLBACK, conf=0.1), "да", cfg)
    assert db.action == Action.COMPLETE
    assert "массаж" in db.reply_text and "Борис" in db.reply_text
    assert "маникюр" not in db.reply_text and "Анна" not in db.reply_text


def test_two_states_do_not_share_manager_state(dm, cfg):
    """DialogManager без per-user состояния: один экземпляр обслуживает многих."""
    a = DialogState(user_id="A")
    b = DialogState(user_id="B")
    # A в booking, B получает order_status — не пересекаются
    dm.handle(a, ir(Intent.BOOKING), "запись", cfg)
    d = dm.handle(b, ir(Intent.ORDER_STATUS, order_id="1003"), "статус", cfg)
    assert d.resolved is True
    assert "выполнен" in d.reply_text
    assert a.active_intent == Intent.BOOKING
    assert b.active_intent is None
