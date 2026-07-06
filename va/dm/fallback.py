"""Политика запасных механик (fallback → escalation).

Правило (§2.3 ТЗ): низкая уверенность / непонятый ввод → 1 уточняющий вопрос;
достигли max_misses промахов подряд ИЛИ пришёл handoff → эскалация на «оператора».

Политика оперирует ТОЛЬКО переданным DialogState (miss_count) и Config
(max_misses). Никакого глобального состояния — изоляция сессий сохраняется.
"""
from __future__ import annotations

from va.config import Config
from va.models import Action, DialogState, DMDecision, Intent

CLARIFY_TEXT = (
    "Не совсем понял, переформулируйте, пожалуйста. "
    "Могу: записать на услугу, статус заказа, цены, позвать оператора."
)
ESCALATE_TEXT = "Передаю вас оператору, он скоро ответит."


class FallbackPolicy:
    """Считает промахи и решает: уточнить или эскалировать."""

    def register_miss(self, state: DialogState) -> None:
        state.miss_count += 1

    def reset_misses(self, state: DialogState) -> None:
        state.miss_count = 0

    def escalate(self, state: DialogState, intent: Intent) -> DMDecision:
        """Передача оператору. Помечает сессию закрытой (escalated)."""
        state.finished = True
        return DMDecision(
            action=Action.ESCALATE,
            intent=intent,
            reply_text=ESCALATE_TEXT,
            escalated=True,
        )

    def clarify_or_escalate(
        self, state: DialogState, cfg: Config, intent: Intent
    ) -> DMDecision:
        """Засчитать промах и решить: уточнение (не добрали max_misses) или эскалация.

        register_miss вызывается ЗДЕСЬ. Порог: при miss_count >= max_misses —
        эскалация, иначе — уточняющий вопрос.
        """
        self.register_miss(state)
        if state.miss_count >= cfg.max_misses:
            return self.escalate(state, intent)
        return DMDecision(
            action=Action.CLARIFY,
            intent=intent,
            reply_text=CLARIFY_TEXT,
        )
