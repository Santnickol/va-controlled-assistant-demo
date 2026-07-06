"""Тесты генеративного слоя (Responder).

Покрыто:
- TemplateResponder: цена известной услуги (из KB), общий запрос перечисляет
  услуги, НЕИЗВЕСТНАЯ услуга → ответ про оператора БЕЗ выдуманной цены (guardrail).
- Фабрика get_responder.
- ClaudeResponder БЕЗ сети: fail-safe по бюджету, fail-safe при ошибке клиента
  (monkeypatch), успешный путь (monkeypatch клиента).
"""
from __future__ import annotations

from va import budget
from va import kb as kbmod
from va.config import Config
from va.llm import ClaudeResponder, TemplateResponder, get_responder
from va.llm.base import GenResult
from va.llm.claude import _FAILSAFE
from va.models import Intent


# ---------- TemplateResponder ----------

def test_template_known_service_price_from_kb():
    r = TemplateResponder()
    gen = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    info = kbmod.SERVICES["стрижка"]
    # Цена и длительность должны совпадать с базой знаний.
    assert str(info["price"]) in gen.text
    assert str(info["duration_min"]) in gen.text
    assert "стрижка" in gen.text.lower()
    assert gen.resolved is True  # вопрос решён по KB


def test_template_known_service_inflected_accusative():
    """PRAVKA 3: услуга в винительном падеже («стрижкУ») тоже находится по KB."""
    r = TemplateResponder()
    gen = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "сколько стоит стрижку")
    assert "1500" in gen.text          # цена стрижки из KB, не оператор
    assert "оператор" not in gen.text.lower()
    assert gen.resolved is True


def test_template_general_query_lists_services():
    r = TemplateResponder()
    gen = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Какие услуги у вас есть?")
    lower = gen.text.lower()
    # Перечислены все услуги из KB с ценами.
    for name, info in kbmod.SERVICES.items():
        assert name in lower
        assert str(info["price"]) in gen.text
    assert gen.resolved is True


def test_template_unknown_service_no_fabricated_price_guardrail():
    """GUARDRAIL: неизвестная услуга → оператор, без выдуманной цены."""
    r = TemplateResponder()
    gen = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит педикюр?")
    out = gen.text
    assert "оператор" in out.lower()
    # Деферал на оператора — НЕ решение.
    assert gen.resolved is False
    # Ни одной цифры (значит — никакой выдуманной цены).
    assert not any(ch.isdigit() for ch in out)
    # И ни одна реальная цена из KB не «протекла».
    for info in kbmod.SERVICES.values():
        assert str(info["price"]) not in out


def test_template_non_pricing_intents_polite_template():
    r = TemplateResponder()
    for intent in (Intent.GREETING, Intent.BOOKING, Intent.ORDER_STATUS,
                   Intent.HANDOFF, Intent.FALLBACK):
        gen = r.generate(intent, {}, kbmod.kb_text(), "привет")
        assert isinstance(gen, GenResult)
        assert gen.text.strip()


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
    """max_llm_calls=0 → API не вызывается, возвращается fail-safe (не решено)."""
    cfg = Config(llm_backend="claude", anthropic_api_key="", max_llm_calls=0)
    r = ClaudeResponder(cfg)
    gen = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    assert gen.text == _FAILSAFE
    assert gen.resolved is False


def test_claude_failsafe_on_client_error():
    """Любая ошибка клиента → fail-safe строка про оператора, без падения."""
    budget.reset()
    cfg = Config(llm_backend="claude", anthropic_api_key="test", max_llm_calls=300)
    r = ClaudeResponder(cfg)
    r.client = _RaisingClient()  # monkeypatch — без сети
    gen = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    assert gen.text == _FAILSAFE
    assert gen.resolved is False
    assert "оператор" in gen.text.lower()


def test_claude_returns_model_text_when_client_ok():
    """Успешный путь: текст модели возвращается как есть (monkeypatch клиента)."""
    budget.reset()
    cfg = Config(llm_backend="claude", anthropic_api_key="test", max_llm_calls=300)
    r = ClaudeResponder(cfg)
    r.client = _OkClient("Стрижка стоит 1500 руб.")
    gen = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    assert gen.text == "Стрижка стоит 1500 руб."
    assert gen.resolved is True


def test_claude_grounding_blocks_hallucinated_price():
    """NUMERIC-GROUNDING: если модель назвала цену, которой НЕТ в базе знаний,
    ответ программно заменяется на fail-safe (защита от выдумок сверх промпта)."""
    budget.reset()
    cfg = Config(llm_backend="claude", anthropic_api_key="test", max_llm_calls=300)
    r = ClaudeResponder(cfg)
    # 9999 нет в базе знаний → выдумка → должна быть перехвачена.
    r.client = _OkClient("Стрижка стоит 9999 руб.")
    gen = r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    assert gen.text == _FAILSAFE
    assert gen.resolved is False


def test_grounding_helpers():
    """Юнит-проверка заземления: числа ответа должны быть подмножеством чисел базы."""
    from va.llm.guardrails import answer_is_grounded, extract_numbers

    kb = kbmod.kb_text()
    assert extract_numbers("цена 1500 руб") == {"1500"}
    assert answer_is_grounded("Стрижка стоит 1500 руб.", kb) is True   # 1500 ∈ KB
    assert answer_is_grounded("Массаж 9999 руб.", kb) is False          # 9999 ∉ KB
    assert answer_is_grounded("Работаем ежедневно, звоните.", kb) is True  # чисел нет


def test_claude_and_nlu_share_budget_counter():
    """PRAVKA 4: NLU и LLM claude-бэкенды используют ОБЩИЙ счётчик бюджета."""
    from va.nlu import ClaudeIntentClassifier

    budget.reset()
    assert budget.count() == 0
    # Один живой вызов через генеративный слой (monkeypatch клиента).
    cfg = Config(llm_backend="claude", anthropic_api_key="test", max_llm_calls=300)
    r = ClaudeResponder(cfg)
    r.client = _OkClient("Стрижка стоит 1500 руб.")
    r.generate(Intent.PRICING, {}, kbmod.kb_text(), "Сколько стоит стрижка?")
    assert budget.count() == 1
    # reset_budget() у NLU-класса сбрасывает ТОТ ЖЕ общий счётчик.
    ClaudeIntentClassifier.reset_budget()
    assert budget.count() == 0
