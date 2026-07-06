"""ClaudeResponder — живой генеративный слой через Anthropic SDK (Claude).

Отвечает на свободные вопросы (pricing) СТРОГО по базе знаний, с системным
промптом-ограничителем из guardrails. Три защитных контура:

1. Предохранитель бюджета — ОБЩИЙ счётчик вызовов (va.budget), единый с
   NLU-слоем (ClaudeIntentClassifier); при превышении cfg.max_llm_calls API
   вообще не вызывается (защита от разорения на демо). Потолок — на СУММУ
   NLU+LLM живых вызовов за процесс.
2. Fail-safe — на ЛЮБОЙ ошибке (нет ключа, сеть, лимит, парсинг) возвращаем
   вежливую заглушку с предложением оператора (resolved=False), а не роняем движок.
3. Guardrail-промпт — модель обязана держаться базы знаний и не выдумывать.

Модель и ключ берутся из Config. Низкая temperature — для предсказуемости.
"""
from __future__ import annotations

import anthropic

from va import budget
from va.config import Config
from va.kb import kb_text
from va.llm.base import GenResult, Responder
from va.llm.guardrails import (
    answer_is_grounded,
    build_answer_system_prompt,
    pricing_user_prompt,
)
from va.models import Intent

# Единый fail-safe ответ на любую нештатную ситуацию живого пути.
_FAILSAFE = "Затрудняюсь ответить, зову оператора."


class ClaudeResponder(Responder):
    """Живой LLM-бэкенд с guardrails, предохранителем бюджета и fail-safe."""

    name = "claude"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        # База знаний — источник правды и для промпта, и для numeric-grounding.
        self._kb = kb_text()
        # Системный промпт-ограничитель фиксируем один раз на базе знаний.
        self._system = build_answer_system_prompt(self._kb)
        # Клиент создаём заранее, если ключ есть; иначе — лениво в generate.
        # Пустой ключ не должен ронять конструктор (нужно для офлайн-тестов).
        self.client = None
        if cfg.anthropic_api_key:
            try:
                self.client = anthropic.Anthropic(api_key=cfg.anthropic_api_key)
            except Exception:
                self.client = None

    def generate(
        self,
        intent: Intent,
        slots: dict,
        kb: str,
        user_text: str,
        context: dict | None = None,
    ) -> GenResult:
        # Предохранитель бюджета: не звать API сверх общего лимита.
        if budget.would_exceed(self.cfg.max_llm_calls):
            return GenResult(_FAILSAFE, resolved=False)

        try:
            if self.client is None:
                self.client = anthropic.Anthropic(api_key=self.cfg.anthropic_api_key)

            budget.incr()
            resp = self.client.messages.create(
                model=self.cfg.claude_model,
                max_tokens=400,
                temperature=0,  # низкая temperature — предсказуемые ответы
                system=self._system,
                messages=[
                    {"role": "user", "content": pricing_user_prompt(user_text)}
                ],
            )
            text = "".join(
                b.text for b in resp.content if getattr(b, "type", None) == "text"
            ).strip()
            if not text:
                return GenResult(_FAILSAFE, resolved=False)
            # Программная проверка заземления: любое число в ответе обязано быть в
            # базе знаний. Иначе — возможная выдумка цены → безопасно к оператору.
            if not answer_is_grounded(text, self._kb):
                return GenResult(_FAILSAFE, resolved=False)
            return GenResult(text, resolved=True)
        except Exception:
            # Fail-safe: любая ошибка → вежливая передача оператору (не решено).
            return GenResult(_FAILSAFE, resolved=False)
