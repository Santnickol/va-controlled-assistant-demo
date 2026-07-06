"""MetricsStore — SQLite-хранилище метрик эксплуатации диалогов.

Пишет каждый ход диалога (turns) и итог сессии (sessions), а также считает
агрегаты для отчёта: containment (доля решённых без оператора), доля эскалаций,
распределение по намерениям. Определение (ТЗ §2.5):

    containment = resolved / (resolved + escalated)   (0 при отсутствии данных)

Потокобезопасность не требуется; соединение открывается один раз и переиспользуется.
"""
from __future__ import annotations

import json
import sqlite3
import time

from va.models import TurnLog

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL,
    user_id     TEXT,
    session_id  TEXT,
    user_text   TEXT,
    intent      TEXT,
    confidence  REAL,
    action      TEXT,
    resolved    INTEGER,
    escalated   INTEGER,
    latency_ms  INTEGER
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    user_id     TEXT,
    resolved    INTEGER DEFAULT 0,
    escalated   INTEGER DEFAULT 0,
    started_ts  REAL,
    ended_ts    REAL
);

CREATE TABLE IF NOT EXISTS dialog_state (
    user_id     TEXT PRIMARY KEY,
    session_id  TEXT,
    state_json  TEXT
);
"""


class MetricsStore:
    """Обёртка над SQLite (WAL): лог ходов/сессий + агрегаты для отчёта."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        # check_same_thread=False — на случай использования из адаптеров/тестов.
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        # WAL — надёжнее при частых записях, меньше блокировок.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # --- запись ---
    def log_turn(self, turn: TurnLog) -> None:
        """Записывает один ход диалога."""
        self.conn.execute(
            "INSERT INTO turns "
            "(ts, user_id, session_id, user_text, intent, confidence, "
            " action, resolved, escalated, latency_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                turn.ts,
                turn.user_id,
                turn.session_id,
                turn.user_text,
                turn.intent,
                turn.confidence,
                turn.action,
                int(turn.resolved),
                int(turn.escalated),
                turn.latency_ms,
            ),
        )
        self.conn.commit()

    def start_session(self, session_id: str, user_id: str) -> None:
        """Открывает сессию (idempotent — повторный вызов не сбрасывает итог)."""
        self.conn.execute(
            "INSERT OR IGNORE INTO sessions "
            "(session_id, user_id, resolved, escalated, started_ts, ended_ts) "
            "VALUES (?, ?, 0, 0, ?, NULL)",
            (session_id, user_id, time.time()),
        )
        self.conn.commit()

    def finalize_session(
        self, session_id: str, resolved: bool, escalated: bool
    ) -> None:
        """Фиксирует итог сессии (resolved/escalated) и время закрытия.

        Если сессия не была открыта явно — создаёт запись (upsert-семантика).
        """
        # Гарантируем наличие строки, затем проставляем итог.
        self.conn.execute(
            "INSERT OR IGNORE INTO sessions "
            "(session_id, user_id, resolved, escalated, started_ts, ended_ts) "
            "VALUES (?, NULL, 0, 0, ?, NULL)",
            (session_id, time.time()),
        )
        self.conn.execute(
            "UPDATE sessions SET resolved=?, escalated=?, ended_ts=? "
            "WHERE session_id=?",
            (int(resolved), int(escalated), time.time(), session_id),
        )
        self.conn.commit()

    # --- персист состояния диалога (устойчивость к перезапуску процесса) ---
    def save_state(self, user_id: str, session_id: str, state_dict: dict) -> None:
        """Сохраняет/перезаписывает состояние диалога пользователя (upsert)."""
        self.conn.execute(
            "INSERT INTO dialog_state (user_id, session_id, state_json) "
            "VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET "
            "session_id=excluded.session_id, state_json=excluded.state_json",
            (user_id, session_id, json.dumps(state_dict, ensure_ascii=False)),
        )
        self.conn.commit()

    def load_state(self, user_id: str) -> dict | None:
        """Возвращает {'session_id':..., 'state':...} или None, если не сохранено."""
        cur = self.conn.execute(
            "SELECT session_id, state_json FROM dialog_state WHERE user_id=?",
            (user_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        # Защита от «отравленной» строки: битый JSON не должен ронять каждый ход
        # пользователя навсегда. При ошибке — чистим запись и начинаем со свежего.
        try:
            state = json.loads(row["state_json"])
        except (ValueError, TypeError):
            self.clear_state(user_id)
            return None
        return {"session_id": row["session_id"], "state": state}

    def clear_state(self, user_id: str) -> None:
        """Удаляет сохранённое состояние диалога пользователя."""
        self.conn.execute("DELETE FROM dialog_state WHERE user_id=?", (user_id,))
        self.conn.commit()

    # --- агрегаты ---
    def total_sessions(self) -> int:
        cur = self.conn.execute("SELECT COUNT(*) AS c FROM sessions")
        return int(cur.fetchone()["c"])

    def resolved_count(self) -> int:
        cur = self.conn.execute(
            "SELECT COUNT(*) AS c FROM sessions WHERE resolved=1"
        )
        return int(cur.fetchone()["c"])

    def escalated_count(self) -> int:
        cur = self.conn.execute(
            "SELECT COUNT(*) AS c FROM sessions WHERE escalated=1"
        )
        return int(cur.fetchone()["c"])

    def containment(self) -> float:
        """resolved / (resolved + escalated); 0.0 при отсутствии данных."""
        resolved = self.resolved_count()
        escalated = self.escalated_count()
        denom = resolved + escalated
        if denom == 0:
            return 0.0
        return resolved / denom

    def intent_distribution(self) -> dict[str, int]:
        """Распределение ходов по намерениям: {intent: count}."""
        cur = self.conn.execute(
            "SELECT intent, COUNT(*) AS c FROM turns GROUP BY intent ORDER BY c DESC"
        )
        return {row["intent"]: int(row["c"]) for row in cur.fetchall()}

    def close(self) -> None:
        self.conn.close()
