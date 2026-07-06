"""Core Engine — связывает слои NLU → Dialog Manager → LLM → Metrics.

Не зависит от Telegram: адаптеры (console/telegram) зовут process_turn() и всё.
Состояние сессий хранится keyed по user_id (изоляция пользователей).
"""
from __future__ import annotations

import time
import uuid

from va.config import Config
from va.kb import kb_text
from va.models import Action, DialogState, Reply, TurnLog
from va.nlu import get_classifier
from va.dm.manager import DialogManager
from va.llm import get_responder
from va.metrics import MetricsStore


def _new_session_id() -> str:
    return uuid.uuid4().hex[:12]


class Engine:
    def __init__(self, cfg: Config | None = None, metrics: MetricsStore | None = None):
        self.cfg = cfg or Config.from_env()
        self.classifier = get_classifier(self.cfg)
        self.dm = DialogManager()
        self.responder = get_responder(self.cfg)
        self.metrics = metrics if metrics is not None else MetricsStore(self.cfg.db_path)
        self._states: dict[str, DialogState] = {}
        self._sessions: dict[str, str] = {}  # user_id -> session_id
        self._kb = kb_text()

    def _state_for(self, user_id: str) -> DialogState:
        if user_id not in self._states:
            # Устойчивость к перезапуску: если состояние есть в БД — восстанавливаем
            # его вместе с сохранённым session_id (активная запись не теряется).
            persisted = self.metrics.load_state(user_id)
            restored = None
            if persisted is not None:
                # Защита от битого снимка (напр. неизвестный Intent после schema
                # drift): не роняем ход — чистим запись и стартуем со свежего.
                try:
                    restored = DialogState.from_dict(persisted["state"])
                    restored.user_id = user_id
                except (ValueError, KeyError, TypeError):
                    self.metrics.clear_state(user_id)
                    restored = None
            if restored is not None:
                self._states[user_id] = restored
                sid = persisted["session_id"] or _new_session_id()
                self._sessions[user_id] = sid
                self.metrics.start_session(sid, user_id)  # idempotent
            else:
                self._states[user_id] = DialogState(user_id=user_id)
                sid = _new_session_id()
                self._sessions[user_id] = sid
                self.metrics.start_session(sid, user_id)
        return self._states[user_id]

    def process_turn(self, user_id: str, text: str) -> Reply:
        t0 = time.time()
        state = self._state_for(user_id)
        session_id = self._sessions[user_id]

        context = {
            "active_intent": state.active_intent.value if state.active_intent else None,
            "pending_slot": state.pending_slot,
        }
        ir = self.classifier.classify(text, context=context)
        decision = self.dm.handle(state, ir, text, self.cfg)

        resolved = decision.resolved
        escalated = decision.escalated

        if decision.needs_generation:
            gen = self.responder.generate(
                decision.intent, decision.gen_slots, self._kb, text, context=context
            )
            reply_text = gen.text
            # resolved определяется результатом генерации (TD1): pricing по KB →
            # resolved; свёлся к оператору → деферал (resolved=False), помечаем как
            # escalated (по смыслу ушёл к оператору) — тогда containment это учтёт.
            resolved = gen.resolved
            escalated = decision.escalated or not gen.resolved
        else:
            reply_text = decision.reply_text

        latency_ms = int((time.time() - t0) * 1000)

        # лог хода
        self.metrics.log_turn(TurnLog(
            ts=TurnLog.now(),
            user_id=user_id,
            session_id=session_id,
            user_text=text,
            intent=decision.intent.value,
            confidence=round(float(ir.confidence), 3),
            action=decision.action.value,
            resolved=resolved,
            escalated=escalated,
            latency_ms=latency_ms,
        ))

        # завершение сессии (resolved/escalated) → финализируем и заводим новую
        if resolved or escalated:
            self.metrics.finalize_session(session_id, resolved, escalated)
            state.reset_flow()
            # reset_flow НЕ трогает miss_count/finished — сбрасываем их здесь,
            # иначе остаточный miss_count утечёт в новую сессию и вызовет ложную
            # мгновенную эскалацию на первом же непонятном ходу.
            state.miss_count = 0
            state.finished = False
            new_sid = _new_session_id()
            self._sessions[user_id] = new_sid
            self.metrics.start_session(new_sid, user_id)

        # Персист актуального состояния на диск (перед return): при перезапуске
        # процесса активная запись пользователя восстановится из БД. После
        # финализации сюда попадает уже НОВОЕ пустое состояние с новым session_id.
        self.metrics.save_state(user_id, self._sessions[user_id], state.to_dict())

        return Reply(
            text=reply_text,
            action=decision.action,
            intent=decision.intent,
            confidence=float(ir.confidence),
            escalated=escalated,
            resolved=resolved,
            latency_ms=latency_ms,
        )
