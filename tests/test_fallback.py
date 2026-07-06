"""Тесты политики fallback: промах → уточнение, добор промахов → эскалация, handoff."""
from __future__ import annotations

import pytest

from va.config import Config
from va.dm.fallback import CLARIFY_TEXT, ESCALATE_TEXT, FallbackPolicy
from va.dm.manager import DialogManager
from va.models import Action, DialogState, Intent, IntentResult


def ir(intent: Intent, conf: float = 0.9, **entities) -> IntentResult:
    return IntentResult(intent=intent, confidence=conf, entities=dict(entities))


@pytest.fixture
def cfg() -> Config:
    return Config()  # max_misses=2


# --- FallbackPolicy напрямую ---

def test_register_and_reset_misses():
    fp = FallbackPolicy()
    st = DialogState(user_id="u")
    assert st.miss_count == 0
    fp.register_miss(st)
    fp.register_miss(st)
    assert st.miss_count == 2
    fp.reset_misses(st)
    assert st.miss_count == 0


def test_clarify_then_escalate(cfg):
    fp = FallbackPolicy()
    st = DialogState(user_id="u")

    d1 = fp.clarify_or_escalate(st, cfg, Intent.FALLBACK)
    assert d1.action == Action.CLARIFY
    assert d1.reply_text == CLARIFY_TEXT
    assert d1.escalated is False
    assert st.miss_count == 1

    d2 = fp.clarify_or_escalate(st, cfg, Intent.FALLBACK)
    assert d2.action == Action.ESCALATE
    assert d2.escalated is True
    assert d2.reply_text == ESCALATE_TEXT
    assert st.miss_count == 2
    assert st.finished is True


def test_escalate_sets_flags():
    fp = FallbackPolicy()
    st = DialogState(user_id="u")
    d = fp.escalate(st, Intent.HANDOFF)
    assert d.action == Action.ESCALATE
    assert d.escalated is True
    assert d.intent == Intent.HANDOFF
    assert st.finished is True


# --- через DialogManager (маршрутизация) ---

def test_low_confidence_first_miss_clarifies(cfg):
    dm = DialogManager()
    st = DialogState(user_id="u")
    d = dm.handle(st, ir(Intent.BOOKING, conf=0.2), "бла бла", cfg)
    assert d.action == Action.CLARIFY
    assert d.reply_text == CLARIFY_TEXT
    assert st.miss_count == 1


def test_two_misses_escalate(cfg):
    dm = DialogManager()
    st = DialogState(user_id="u")
    d1 = dm.handle(st, ir(Intent.FALLBACK, conf=0.1), "??", cfg)
    assert d1.action == Action.CLARIFY
    d2 = dm.handle(st, ir(Intent.FALLBACK, conf=0.1), "???", cfg)
    assert d2.action == Action.ESCALATE
    assert d2.escalated is True
    assert st.finished is True


def test_explicit_fallback_intent_confident_still_miss(cfg):
    # даже уверенный fallback-intent = промах
    dm = DialogManager()
    st = DialogState(user_id="u")
    d = dm.handle(st, ir(Intent.FALLBACK, conf=0.99), "непонятное", cfg)
    assert d.action == Action.CLARIFY
    assert st.miss_count == 1


def test_handoff_escalates_via_manager(cfg):
    dm = DialogManager()
    st = DialogState(user_id="u")
    d = dm.handle(st, ir(Intent.HANDOFF), "хочу оператора", cfg)
    assert d.action == Action.ESCALATE
    assert d.escalated is True
    assert d.intent == Intent.HANDOFF


def test_handoff_low_confidence_treated_as_miss(cfg):
    # неуверенный handoff не эскалирует сразу — идёт как промах
    dm = DialogManager()
    st = DialogState(user_id="u")
    d = dm.handle(st, ir(Intent.HANDOFF, conf=0.2), "мутная фраза", cfg)
    assert d.action == Action.CLARIFY
    assert st.miss_count == 1


def test_miss_then_success_resets(cfg):
    dm = DialogManager()
    st = DialogState(user_id="u")
    dm.handle(st, ir(Intent.FALLBACK, conf=0.1), "??", cfg)
    assert st.miss_count == 1
    # успешный роутинг сбрасывает? booking-старт вызывает reset_misses
    dm.handle(st, ir(Intent.BOOKING), "запись", cfg)
    assert st.miss_count == 0


def test_custom_max_misses_three():
    dm = DialogManager()
    cfg = Config(max_misses=3)
    st = DialogState(user_id="u")
    assert dm.handle(st, ir(Intent.FALLBACK, conf=0.1), "a", cfg).action == Action.CLARIFY
    assert dm.handle(st, ir(Intent.FALLBACK, conf=0.1), "b", cfg).action == Action.CLARIFY
    assert dm.handle(st, ir(Intent.FALLBACK, conf=0.1), "c", cfg).action == Action.ESCALATE
