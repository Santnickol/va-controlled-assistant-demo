"""Тесты NLU-слоя: RuleIntentClassifier, фабрика, ClaudeIntentClassifier (без сети),
и проверка качества rule-бэкенда на eval-датасете.

Все тесты офлайн: реальные сетевые вызовы к Claude НЕ делаются.
"""
from __future__ import annotations

import pytest

from va.config import Config
from va.eval import evaluate, load_dataset
from va.models import Intent, IntentResult
from va.nlu import (
    ClaudeIntentClassifier,
    RuleIntentClassifier,
    get_classifier,
)


@pytest.fixture
def rule():
    return RuleIntentClassifier()


# --- базовое распознавание каждого намерения ----------------------------------
@pytest.mark.parametrize(
    "text,expected",
    [
        ("Привет!", Intent.GREETING),
        ("Здравствуйте, добрый день", Intent.GREETING),
        ("хочу записаться на стрижку", Intent.BOOKING),
        ("запишите меня на маникюр завтра", Intent.BOOKING),
        ("какой статус заказа 1001", Intent.ORDER_STATUS),
        ("где мой заказ 2050", Intent.ORDER_STATUS),
        ("сколько стоит стрижка", Intent.PRICING),
        ("покажите ваш прайс", Intent.PRICING),
        ("позовите оператора", Intent.HANDOFF),
        ("у меня жалоба, соедините с менеджером", Intent.HANDOFF),
    ],
)
def test_rule_recognizes_each_intent(rule, text, expected):
    res = rule.classify(text)
    assert res.intent is expected
    assert res.backend == "rule"


# --- пороги уверенности --------------------------------------------------------
def test_rule_confident_on_strong_match(rule):
    res = rule.classify("хочу записаться на массаж")
    assert res.intent is Intent.BOOKING
    assert 0.85 <= res.confidence <= 0.95


def test_rule_multiple_signals_higher_confidence(rule):
    # несколько pricing-сигналов ("сколько стоит" + "цена")
    strong = rule.classify("сколько стоит стрижка, какая цена?")
    one = rule.classify("почём стрижка")
    assert strong.intent is Intent.PRICING
    assert strong.confidence >= one.confidence


def test_rule_fallback_low_confidence(rule):
    res = rule.classify("асдфгхжклапролд")
    assert res.intent is Intent.FALLBACK
    assert res.confidence == pytest.approx(0.3, abs=0.01)


def test_rule_empty_text_is_fallback(rule):
    res = rule.classify("   ")
    assert res.intent is Intent.FALLBACK
    assert res.confidence < 0.55  # ниже дефолтного порога


# --- извлечение сущностей ------------------------------------------------------
def test_rule_extracts_service(rule):
    res = rule.classify("хочу записаться на окрашивание")
    assert res.intent is Intent.BOOKING
    assert res.entities.get("service") == "окрашивание"


def test_rule_extracts_service_inflected(rule):
    # словоформа: "на стрижку" → услуга "стрижка"
    res = rule.classify("запишите на стрижку")
    assert res.intent is Intent.BOOKING
    assert res.entities.get("service") == "стрижка"


@pytest.mark.parametrize(
    "text,expected_date",
    [
        ("запишите на маникюр завтра", "завтра"),
        ("хочу на массаж сегодня", "сегодня"),
        ("запись на стрижку 12.08", "12.08"),
    ],
)
def test_rule_extracts_date_narrow(rule, text, expected_date):
    res = rule.classify(text)
    assert res.intent is Intent.BOOKING
    assert res.entities.get("date") == expected_date


def test_rule_extracts_order_id(rule):
    res = rule.classify("статус заказа 1002")
    assert res.intent is Intent.ORDER_STATUS
    assert res.entities.get("order_id") == "1002"


def test_rule_service_plus_date_implies_booking(rule):
    # ни одного booking-слова, но услуга + дата → booking
    res = rule.classify("окрашивание завтра")
    assert res.intent is Intent.BOOKING
    assert res.entities.get("service") == "окрашивание"
    assert res.entities.get("date") == "завтра"


def test_rule_pricing_beats_booking_when_both(rule):
    # "сколько стоит записаться" — про цену, не про запись
    res = rule.classify("сколько стоит записаться на стрижку")
    assert res.intent is Intent.PRICING


def test_rule_pricing_for_unknown_service(rule):
    # Вопрос о цене несуществующей услуги — всё равно PRICING, не FALLBACK
    # (честный «нет в прайсе» даст следующий слой, а не NLU).
    res = rule.classify("сколько стоит полёт на луну")
    assert res.intent is Intent.PRICING


def test_rule_is_case_insensitive(rule):
    lo = rule.classify("привет")
    hi = rule.classify("ПРИВЕТ")
    assert lo.intent is hi.intent is Intent.GREETING


# --- фабрика -------------------------------------------------------------------
def test_factory_rule_backend():
    cfg = Config(nlu_backend="rule")
    clf = get_classifier(cfg)
    assert isinstance(clf, RuleIntentClassifier)
    assert clf.name == "rule"


def test_factory_claude_backend():
    cfg = Config(nlu_backend="claude", anthropic_api_key="")
    clf = get_classifier(cfg)
    assert isinstance(clf, ClaudeIntentClassifier)
    assert clf.name == "claude"


def test_factory_unknown_backend_defaults_to_rule():
    cfg = Config(nlu_backend="whatever")
    clf = get_classifier(cfg)
    assert isinstance(clf, RuleIntentClassifier)


# --- ClaudeIntentClassifier: БЕЗ сети ------------------------------------------
def test_claude_no_key_is_failsafe_fallback():
    cfg = Config(nlu_backend="claude", anthropic_api_key="")
    clf = ClaudeIntentClassifier(cfg)
    res = clf.classify("сколько стоит стрижка")
    assert res.intent is Intent.FALLBACK
    assert res.confidence == 0.0
    assert res.backend == "claude"


class _FakeBlock:
    def __init__(self, text):
        self.text = text


class _FakeResp:
    def __init__(self, text):
        self.content = [_FakeBlock(text)]


class _FakeMessages:
    def __init__(self, payload):
        self._payload = payload
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return _FakeResp(self._payload)


class _FakeClient:
    def __init__(self, payload):
        self.messages = _FakeMessages(payload)


def test_claude_parses_canonical_json(monkeypatch):
    cfg = Config(nlu_backend="claude", anthropic_api_key="sk-test")
    clf = ClaudeIntentClassifier(cfg)
    ClaudeIntentClassifier.reset_budget()
    payload = '{"intent": "booking", "confidence": 0.9, "entities": {"service": "стрижка"}}'
    monkeypatch.setattr(clf, "_get_client", lambda: _FakeClient(payload))
    res = clf.classify("запишите на стрижку")
    assert res.intent is Intent.BOOKING
    assert res.confidence == pytest.approx(0.9)
    assert res.entities.get("service") == "стрижка"
    assert res.backend == "claude"


def test_claude_parses_json_wrapped_in_text(monkeypatch):
    cfg = Config(nlu_backend="claude", anthropic_api_key="sk-test")
    clf = ClaudeIntentClassifier(cfg)
    ClaudeIntentClassifier.reset_budget()
    payload = 'Вот результат:\n{"intent": "handoff", "confidence": 0.8, "entities": {}}\nготово'
    monkeypatch.setattr(clf, "_get_client", lambda: _FakeClient(payload))
    res = clf.classify("позовите оператора")
    assert res.intent is Intent.HANDOFF
    assert res.confidence == pytest.approx(0.8)


def test_claude_bad_json_is_failsafe(monkeypatch):
    cfg = Config(nlu_backend="claude", anthropic_api_key="sk-test")
    clf = ClaudeIntentClassifier(cfg)
    ClaudeIntentClassifier.reset_budget()
    monkeypatch.setattr(clf, "_get_client", lambda: _FakeClient("это не json вообще"))
    res = clf.classify("привет")
    assert res.intent is Intent.FALLBACK
    assert res.confidence == 0.0


def test_claude_invalid_intent_value_is_failsafe(monkeypatch):
    cfg = Config(nlu_backend="claude", anthropic_api_key="sk-test")
    clf = ClaudeIntentClassifier(cfg)
    ClaudeIntentClassifier.reset_budget()
    payload = '{"intent": "buy_stuff", "confidence": 0.99, "entities": {}}'
    monkeypatch.setattr(clf, "_get_client", lambda: _FakeClient(payload))
    res = clf.classify("что-то")
    assert res.intent is Intent.FALLBACK
    assert res.confidence == 0.0


def test_claude_budget_guard_stops_api_calls(monkeypatch):
    cfg = Config(nlu_backend="claude", anthropic_api_key="sk-test", max_llm_calls=2)
    clf = ClaudeIntentClassifier(cfg)
    ClaudeIntentClassifier.reset_budget()
    fake = _FakeClient('{"intent": "greeting", "confidence": 0.9, "entities": {}}')
    monkeypatch.setattr(clf, "_get_client", lambda: fake)

    r1 = clf.classify("привет")
    r2 = clf.classify("привет")
    assert r1.intent is Intent.GREETING
    assert r2.intent is Intent.GREETING
    assert fake.messages.calls == 2
    # третий вызов — предохранитель бюджета: API не зовём, FALLBACK
    r3 = clf.classify("привет")
    assert r3.intent is Intent.FALLBACK
    assert r3.confidence == 0.0
    assert fake.messages.calls == 2  # не увеличилось


def test_claude_network_error_is_failsafe(monkeypatch):
    cfg = Config(nlu_backend="claude", anthropic_api_key="sk-test")
    clf = ClaudeIntentClassifier(cfg)
    ClaudeIntentClassifier.reset_budget()

    class _Boom:
        @property
        def messages(self):
            raise RuntimeError("network down")

    monkeypatch.setattr(clf, "_get_client", lambda: _Boom())
    res = clf.classify("привет")
    assert res.intent is Intent.FALLBACK
    assert res.confidence == 0.0


# --- качество rule-бэкенда на eval-датасете -----------------------------------
def test_rule_eval_accuracy_threshold():
    dataset = load_dataset()
    assert 36 <= len(dataset) <= 50, "датасет должен быть 36-50 строк"
    clf = RuleIntentClassifier()
    metrics = evaluate(clf, dataset)
    assert metrics["accuracy"] >= 0.75, (
        f"rule accuracy {metrics['accuracy']:.3f} < 0.75; "
        f"ошибки: {[(t, tr, pr) for (t, tr, pr) in metrics['predictions'] if tr != pr]}"
    )


def test_dataset_labels_are_valid():
    dataset = load_dataset()
    valid = {i.value for i in Intent}
    for row in dataset:
        assert row["intent"] in valid
        assert isinstance(row["text"], str) and row["text"].strip()
