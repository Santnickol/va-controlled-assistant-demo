"""Диалоговый менеджер: машина состояний + слот-филлинг + ветвление.

DialogManager.handle(state, ir, user_text, cfg) -> DMDecision.

Ключевой инвариант ИЗОЛЯЦИИ СЕССИЙ: менеджер не хранит НИКАКОГО состояния между
вызовами — всё живёт в переданном DialogState. Два разных state полностью
независимы, даже если чередовать их вызовы. Session-store (keyed по user_id) —
забота движка/адаптера, не DM.

Гибрид «сценарий + LLM» (§2.4): детерминированные сценарные тексты DM компонует
сам (reply_text). Только для свободного ответа (pricing) ставит
needs_generation=True — тогда движок зовёт LLM-слой. Сам DM LLM не вызывает и
остаётся полностью тестируемым офлайн.
"""
from __future__ import annotations

from typing import Optional

from va import kb
from va.config import Config
from va.dm import flows
from va.dm.fallback import FallbackPolicy
from va.models import Action, DialogState, DMDecision, Intent, IntentResult

# Глобальные команды отмены (сравнение без регистра/пробелов).
CANCEL_WORDS = {"отмена", "стоп", "/cancel", "cancel"}
# Утвердительные/отрицательные ответы на подтверждение.
CONFIRM_YES = {"да", "ага", "верно", "подтверждаю", "yes", "ок", "окей"}
CONFIRM_NO = {"нет", "не", "no", "неверно", "отмени"}

GREETING_TEXT = (
    "Здравствуйте! Я помогу записаться на услугу, узнать статус заказа "
    "или цены. Что вас интересует?"
)
CANCEL_TEXT = "Хорошо, отменил. Чем ещё помочь?"


class DialogManager:
    """Сценарная машина состояний. Без per-user глобального состояния."""

    def __init__(self, fallback: Optional[FallbackPolicy] = None) -> None:
        self.fallback = fallback or FallbackPolicy()

    # --- публичный вход ---

    def handle(
        self, state: DialogState, ir: IntentResult, user_text: str, cfg: Config
    ) -> DMDecision:
        text_norm = user_text.strip().lower()

        # a. ГЛОБАЛЬНАЯ ОТМЕНА — в любой момент сбрасывает сценарий.
        if text_norm in CANCEL_WORDS:
            state.reset_flow()
            self.fallback.reset_misses(state)
            return DMDecision(
                action=Action.CANCEL,
                intent=ir.intent,
                reply_text=CANCEL_TEXT,
            )

        # b. HANDOFF (уверенно) — сразу эскалация.
        if ir.intent == Intent.HANDOFF and ir.is_confident(cfg.confidence_threshold):
            return self.fallback.escalate(state, Intent.HANDOFF)

        # c. АКТИВНЫЙ СЦЕНАРИЙ — трактуем ввод как ответ на слот/подтверждение.
        if state.active_intent is not None:
            return self._continue_flow(state, ir, user_text, cfg)

        # d. НЕТ активного сценария — маршрутизация по намерению.
        return self._route(state, ir, user_text, cfg)

    # --- активный сценарий ---

    def _continue_flow(
        self, state: DialogState, ir: IntentResult, user_text: str, cfg: Config
    ) -> DMDecision:
        flow = flows.get_flow(state.active_intent)
        assert flow is not None  # active_intent ставится только для сценарных намерений

        # Ждём подтверждения (все слоты собраны).
        if state.awaiting_confirm:
            return self._handle_confirm(state, ir, user_text, cfg, flow)

        # Иначе — ответ на текущий слот.
        slot = state.pending_slot
        assert slot is not None
        normalized = self._extract_slot_value(flow, slot, ir, user_text)

        if normalized is None:
            # Промах в слоте: переспросить именно по этому слоту или эскалировать.
            self.fallback.register_miss(state)
            if state.miss_count >= cfg.max_misses:
                return self.fallback.escalate(state, state.active_intent)
            return DMDecision(
                action=Action.CLARIFY,
                intent=state.active_intent,
                reply_text="Не распознал значение. " + flow.question_for(slot),
            )

        # Валидно — заполняем слот и двигаемся дальше.
        state.slots[slot] = normalized
        self.fallback.reset_misses(state)
        return self._advance(state, flow)

    def _handle_confirm(
        self,
        state: DialogState,
        ir: IntentResult,
        user_text: str,
        cfg: Config,
        flow: flows.Flow,
    ) -> DMDecision:
        ans = user_text.strip().lower()

        if ans in CONFIRM_YES:
            intent = state.active_intent
            slots = dict(state.slots)
            state.reset_flow()
            self.fallback.reset_misses(state)
            state.finished = True
            return DMDecision(
                action=Action.COMPLETE,
                intent=intent,
                reply_text=self._completion_text(intent, slots),
                resolved=True,
            )

        if ans in CONFIRM_NO:
            state.reset_flow()
            self.fallback.reset_misses(state)
            return DMDecision(
                action=Action.CANCEL,
                intent=ir.intent,
                reply_text=CANCEL_TEXT,
            )

        # Непонятный ответ на подтверждение — промах, переспросить/эскалировать.
        self.fallback.register_miss(state)
        if state.miss_count >= cfg.max_misses:
            return self.fallback.escalate(state, state.active_intent)
        return DMDecision(
            action=Action.CLARIFY,
            intent=state.active_intent,
            reply_text="Ответьте «да» или «нет». " + self._confirm_question(state.slots),
        )

    def _advance(self, state: DialogState, flow: flows.Flow) -> DMDecision:
        """Спросить следующий недостающий слот, либо перейти к подтверждению/ответу."""
        for slot in flow.slots:
            if slot not in state.slots:
                state.pending_slot = slot
                return DMDecision(
                    action=Action.ASK_SLOT,
                    intent=state.active_intent,
                    reply_text=flow.question_for(slot),
                )

        # Все слоты собраны.
        state.pending_slot = None

        # ORDER_STATUS — подтверждение не нужно, сразу отвечаем статусом.
        # На этом слоте order_id уже прошёл валидацию ФОРМАТА (только цифры);
        # существование заказа проверяем здесь (нет заказа → «не найден»).
        if state.active_intent == Intent.ORDER_STATUS:
            oid = state.slots["order_id"]
            state.reset_flow()
            state.finished = True
            return self._order_status_result(oid)

        # BOOKING — спрашиваем подтверждение с перечислением собранного.
        state.awaiting_confirm = True
        return DMDecision(
            action=Action.ASK_SLOT,
            intent=state.active_intent,
            reply_text=self._confirm_question(state.slots),
        )

    # --- маршрутизация (нет активного сценария) ---

    def _route(
        self, state: DialogState, ir: IntentResult, user_text: str, cfg: Config
    ) -> DMDecision:
        # Низкая уверенность → как fallback (промах).
        if not ir.is_confident(cfg.confidence_threshold):
            return self.fallback.clarify_or_escalate(state, cfg, Intent.FALLBACK)

        intent = ir.intent

        if intent == Intent.GREETING:
            return DMDecision(
                action=Action.ANSWER,
                intent=Intent.GREETING,
                reply_text=GREETING_TEXT,
                resolved=False,  # диалог продолжается
            )

        if intent == Intent.PRICING:
            # Свободный ответ — генерит LLM-слой в движке (DM его НЕ зовёт).
            # resolved НЕ хардкодим: он определится по результату генерации
            # (GenResult.resolved). Если ответ свёлся к оператору (услуги нет /
            # данных нет / fail-safe) — движок пометит ход как деферал (TD1).
            return DMDecision(
                action=Action.ANSWER,
                intent=Intent.PRICING,
                needs_generation=True,
                gen_slots={"user_text": user_text},
            )

        if intent == Intent.BOOKING:
            return self._start_booking(state, ir)

        if intent == Intent.ORDER_STATUS:
            return self._start_order_status(state, ir)

        # FALLBACK-намерение (или что-то нероутируемое) → промах.
        return self.fallback.clarify_or_escalate(state, cfg, Intent.FALLBACK)

    def _start_booking(self, state: DialogState, ir: IntentResult) -> DMDecision:
        flow = flows.get_flow(Intent.BOOKING)
        state.active_intent = Intent.BOOKING
        state.slots = {}
        state.pending_slot = None
        state.awaiting_confirm = False
        self.fallback.reset_misses(state)
        self._prefill_from_entities(state, ir, flow)
        return self._advance(state, flow)

    def _start_order_status(self, state: DialogState, ir: IntentResult) -> DMDecision:
        flow = flows.get_flow(Intent.ORDER_STATUS)
        # Номер уже есть в сущностях и в формате цифр → сразу отвечаем (существует —
        # статус, не существует — «не найден»), сценарий не заводим.
        raw = ir.entities.get("order_id")
        if raw is not None:
            value = flow.validate("order_id", str(raw))
            if value is not None:
                return self._order_status_result(value)

        # Иначе (номера нет или не цифры) — старт сценария, спрашиваем номер.
        state.active_intent = Intent.ORDER_STATUS
        state.slots = {}
        state.awaiting_confirm = False
        state.pending_slot = "order_id"
        self.fallback.reset_misses(state)
        return DMDecision(
            action=Action.ASK_SLOT,
            intent=Intent.ORDER_STATUS,
            reply_text=flow.question_for("order_id"),
        )

    # --- вспомогательное ---

    def _order_status_result(self, oid: str) -> DMDecision:
        """Готовый ответ по номеру заказа (формат уже проверен — только цифры).

        Существует → статус; не существует → «не найден» (сценарий закрыт,
        resolved=True в обоих случаях — вопрос обработан детерминированно).
        """
        status = kb.order_status(oid)
        if status is None:
            reply = (
                f'Заказ {oid} не найден. '
                f'Проверьте номер или напишите "оператор".'
            )
        else:
            reply = f"Заказ {oid}: {status}."
        return DMDecision(
            action=Action.ANSWER,
            intent=Intent.ORDER_STATUS,
            reply_text=reply,
            resolved=True,
        )

    def _prefill_from_entities(
        self, state: DialogState, ir: IntentResult, flow: flows.Flow
    ) -> None:
        """Предзаполнить слоты валидными значениями из сущностей NLU."""
        for slot in flow.slots:
            raw = ir.entities.get(slot)
            if raw is None:
                continue
            value = flow.validate(slot, str(raw))
            if value is not None:
                state.slots[slot] = value

    def _extract_slot_value(
        self, flow: flows.Flow, slot: str, ir: IntentResult, user_text: str
    ) -> Optional[str]:
        """Значение слота: сначала пробуем сущность NLU, затем сырой текст."""
        raw = ir.entities.get(slot)
        if raw is not None:
            value = flow.validate(slot, str(raw))
            if value is not None:
                return value
        return flow.validate(slot, user_text)

    def _confirm_question(self, slots: dict) -> str:
        return (
            "Проверьте запись — услуга: {service}, дата: {date}, имя: {name}. "
            "Всё верно? (да/нет)"
        ).format(
            service=slots.get("service", "—"),
            date=slots.get("date", "—"),
            name=slots.get("name", "—"),
        )

    def _completion_text(self, intent: Intent, slots: dict) -> str:
        if intent == Intent.BOOKING:
            return (
                "Готово! Записал вас: услуга {service}, дата {date}, имя {name}. "
                "Ждём вас!"
            ).format(
                service=slots.get("service", "—"),
                date=slots.get("date", "—"),
                name=slots.get("name", "—"),
            )
        return "Готово!"
