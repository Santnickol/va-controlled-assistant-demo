"""ClaudeResponder — живой генеративный слой через Anthropic SDK (Claude).

Отвечает на свободные вопросы (pricing) СТРОГО по базе знаний, с системным
промптом-ограничителем из guardrails. Три защитных контура:

1. Предохранитель бюджета — классовый счётчик вызовов; при превышении
   cfg.max_llm_calls API вообще не вызывается (защита от разорения на демо).
2. Fail-safe — на ЛЮБОЙ ошибке (нет ключа, сеть, лимит, парсинг) возвращаем
   вежливую заглушку с предложением оператора, а не роняем движок.
3. Guardrail-промпт — модель обязана держаться базы знаний и не выдумывать.

Модель и ключ берутся из Config. Низкая temperature — для предсказуемости.
"""
from __future__ import annotations

import anthropic

from va.config import Config
from va.kb import kb_text
from va.llm.base import Responder
from va.llm.guardrails import build_answer_system_prompt, pricing_user_prompt
from va.models import Intent

# Единый fail-safe ответ на любую нештатную ситуацию живого пути.
_FAILSAFE = "Затрудняюсь ответить, зову оператора."


class ClaudeResponder(Responder):
    """Живой LLM-бэкенд с guardrails, предохранителем бюджета и fail-safe."""

    name = "claude"

    # Классовый счётчик живых вызовов за процесс (общий на все инстансы).
    _call_count = 0

    def __init__(self, cfg: Config):
        self.cfg = cfg
        # Системный промпт-ограничитель фиксируем один раз на базе знаний.
        self._system = build_answer_system_prompt(kb_text())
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
    ) -> str:
        cls = type(self)

        # Предохранитель бюджета: не звать API сверх лимита.
        if cls._call_count >= self.cfg.max_llm_calls:
            return _FAILSAFE

        try:
            if self.client is None:
                self.client = anthropic.Anthropic(api_key=self.cfg.anthropic_api_key)

            cls._call_count += 1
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
            return text or _FAILSAFE
        except Exception:
            # Fail-safe: любая ошибка → вежливая передача оператору.
            return _FAILSAFE
