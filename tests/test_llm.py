"""Тесты генеративного слоя (Responder).

Покрыто:
- TemplateResponder: цена известной услуги (из KB), общий запрос перечисляет
  услуги, НЕИЗВЕСТНАЯ услуга → ответ про оператора БЕЗ выдуманной цены (guardrail).
- Фабрика get_responder.
- ClaudeResponder БЕЗ сети: fail-safe по бюджету, fail-safe при ошибке клиента
  (monkeypatch), успешный путь (monkeypatch клиента).
"""
from __future__ import annotations

from va import kb as kbmod
from va.config import Config
from va.llm import ClaudeResponder, TemplateResponder, get_responder
from va.llm.claude import _FAILSAFE
from va.models import Intent


# ---------- TemplateResponder ----------

def test_template_known_service_price_from_kb():
    r = TemplateResponder()
    out = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    info = kbmod.SERVICES["стрижка"]
    # Цена и длительность должны совпадать с базой знаний.
    assert str(info["price"]) in out
    assert str(info["duration_min"]) in out
    assert "стрижка" in out.lower()


def test_template_general_query_lists_services():
    r = TemplateResponder()
    out = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Какие услуги у вас есть?")
    lower = out.lower()
    # Перечислены все услуги из KB с ценами.
    for name, info in kbmod.SERVICES.items():
        assert name in lower
        assert str(info["price"]) in out


def test_template_unknown_service_no_fabricated_price_guardrail():
    """GUARDRAIL: неизвестная услуга → оператор, без выдуманной цены."""
    r = TemplateResponder()
    out = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит педикюр?")
    assert "оператор" in out.lower()
    # Ни одной цифры (значит — никакой выдуманной цены).
    assert not any(ch.isdigit() for ch in out)
    # И ни одна реальная цена из KB не «протекла».
    for info in kbmod.SERVICES.values():
        assert str(info["price"]) not in out


def test_template_non_pricing_intents_polite_template():
    r = TemplateResponder()
    for intent in (Intent.GREETING, Intent.BOOKING, Intent.ORDER_STATUS,
                   Intent.HANDOFF, Intent.FALLBACK):
        out = r.generate(intent, {}, kbmod.kb_text(), "привет")
        assert isinstance(out, str) and out.strip()


# ---------- Фабрика ----------

def test_get_responder_factory():
    assert isinstance(get_responder(Config(llm_backend="template")), TemplateResponder)
    # claude-бэкенд без ключа не должен звать сеть при создании.
    r = get_responder(Config(llm_backend="claude", anthropic_api_key=""))
    assert isinstance(r, ClaudeResponder)
    # Неизвестный бэкенд → безопасный офлайн-дефолт.
    assert isinstance(get_responder(Config(llm_backend="???")), TemplateResponder)


# ---------- ClaudeResponder (без реальной сети) ----------

class _RaisingClient:
    class messages:
        @staticmethod
        def create(**kwargs):
            raise RuntimeError("boom (не должно ронять движок)")


class _FakeBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeResp:
    def __init__(self, text):
        self.content = [_FakeBlock(text)]


class _OkClient:
    def __init__(self, text):
        self._text = text

    class _Messages:
        def __init__(self, text):
            self._text = text

        def create(self, **kwargs):
            return _FakeResp(self._text)

    @property
    def messages(self):
        return _OkClient._Messages(self._text)


def test_claude_budget_guard_returns_operator_without_network():
    """max_llm_calls=0 → API не вызывается, возвращается fail-safe."""
    cfg = Config(llm_backend="claude", anthropic_api_key="", max_llm_calls=0)
    r = ClaudeResponder(cfg)
    out = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    assert out == _FAILSAFE


def test_claude_failsafe_on_client_error():
    """Любая ошибка клиента → fail-safe строка про оператора, без падения."""
    cfg = Config(llm_backend="claude", anthropic_api_key="test", max_llm_calls=300)
    r = ClaudeResponder(cfg)
    r.client = _RaisingClient()  # monkeypatch — без сети
    out = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    assert out == _FAILSAFE
    assert "оператор" in out.lower()


def test_claude_returns_model_text_when_client_ok():
    """Успешный путь: текст модели возвращается как есть (monkeypatch клиента)."""
    cfg = Config(llm_backend="claude", anthropic_api_key="test", max_llm_calls=300)
    r = ClaudeResponder(cfg)
    r.client = _OkClient("Стрижка стоит 1500 руб.")
    out = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    assert out == "Стрижка стоит 1500 руб."
