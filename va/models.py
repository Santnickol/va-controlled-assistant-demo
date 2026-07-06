"""Общие модели данных ядра. Контракты между слоями (NLU / DM / LLM / Metrics).

Этот модуль — «язык», на котором разговаривают все слои. Менять осторожно:
от него зависят nlu/, dm/, llm/, metrics/, engine.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Intent(str, Enum):
    """Фиксированный набор намерений демо-ассистента (контролируемый VA)."""
    GREETING = "greeting"
    BOOKING = "booking"
    ORDER_STATUS = "order_status"
    PRICING = "pricing"
    HANDOFF = "handoff"
    FALLBACK = "fallback"  # не распознано


@dataclass
class IntentResult:
    """Результат работы NLU: намерение + сущности + уверенность."""
    intent: Intent
    confidence: float  # 0.0..1.0
    entities: dict = field(default_factory=dict)
    # какой бэкенд выдал (для eval/логов): "rule" | "claude"
    backend: str = "rule"

    def is_confident(self, threshold: float) -> bool:
        return self.confidence >= threshold


class Action(str, Enum):
    """Что движок сделал на этом ходу (для метрик)."""
    ANSWER = "answer"            # ответил по сценарию/KB
    ASK_SLOT = "ask_slot"        # спросил недостающий слот
    CLARIFY = "clarify"          # уточнение после промаха (fallback retry)
    ESCALATE = "escalate"        # передача оператору
    COMPLETE = "complete"        # сценарий доведён до конца (resolved)
    CANCEL = "cancel"            # пользователь отменил


@dataclass
class Reply:
    """Ответ движка адаптеру (Telegram/Console)."""
    text: str
    action: Action
    intent: Intent
    confidence: float = 0.0
    escalated: bool = False
    resolved: bool = False
    latency_ms: int = 0


@dataclass
class DialogState:
    """Состояние сессии одного пользователя. Хранится keyed по user_id."""
    user_id: str
    active_intent: Optional[Intent] = None       # текущий сценарий (None = idle)
    slots: dict = field(default_factory=dict)     # собранные слоты
    pending_slot: Optional[str] = None            # какой слот ждём сейчас
    miss_count: int = 0                           # подряд непонятых ходов (для эскалации)
    awaiting_confirm: bool = False                # ждём подтверждения перед завершением
    finished: bool = False                        # сессия закрыта (resolved/escalated)

    def reset_flow(self) -> None:
        """Сброс текущего сценария (после завершения/отмены), сессия остаётся."""
        self.active_intent = None
        self.slots = {}
        self.pending_slot = None
        self.awaiting_confirm = False
        # miss_count и finished сбрасываются политиками отдельно

    # --- сериализация (персист состояния в SQLite, устойчивость к перезапуску) ---
    def to_dict(self) -> dict:
        """Плоский JSON-совместимый снимок состояния (Intent → .value)."""
        return {
            "user_id": self.user_id,
            "active_intent": self.active_intent.value if self.active_intent else None,
            "slots": dict(self.slots),
            "pending_slot": self.pending_slot,
            "miss_count": int(self.miss_count),
            "awaiting_confirm": bool(self.awaiting_confirm),
            "finished": bool(self.finished),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DialogState":
        """Восстановление состояния из снимка (Intent — из строки)."""
        ai = data.get("active_intent")
        return cls(
            user_id=data.get("user_id", ""),
            active_intent=Intent(ai) if ai else None,
            slots=dict(data.get("slots") or {}),
            pending_slot=data.get("pending_slot"),
            miss_count=int(data.get("miss_count", 0)),
            awaiting_confirm=bool(data.get("awaiting_confirm", False)),
            finished=bool(data.get("finished", False)),
        )


@dataclass
class DMDecision:
    """Решение диалогового менеджера на один ход. Контракт между DM и движком.

    DM сам компонует детерминированный текст системных/сценарных сообщений (reply_text).
    Только для СВОБОДНЫХ ответов (pricing) он ставит needs_generation=True — тогда движок
    зовёт LLM-слой (Responder) и берёт его текст. Так DM остаётся полностью тестируемым
    офлайн, а к LLM уходит лишь то, что реально требует генерации.
    """
    action: Action
    intent: Intent
    reply_text: str = ""             # детерминированный текст DM (система/сценарий)
    needs_generation: bool = False   # True → движок зовёт Responder (free-form, pricing)
    gen_slots: dict = field(default_factory=dict)  # что передать в LLM для генерации
    escalated: bool = False
    resolved: bool = False


@dataclass
class TurnLog:
    """Одна запись в метрики: ход диалога."""
    ts: float
    user_id: str
    session_id: str
    user_text: str
    intent: str
    confidence: float
    action: str
    resolved: bool
    escalated: bool
    latency_ms: int

    @staticmethod
    def now() -> float:
        return time.time()
