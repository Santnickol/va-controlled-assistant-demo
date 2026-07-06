"""`python -m va.metrics` — печатает отчёт по БД из Config.from_env().db_path.

Если БД нет или в ней нет данных — печатает «нет данных».
"""
from __future__ import annotations

import os

from va.config import Config
from va.metrics.report import format_report
from va.metrics.store import MetricsStore


def main() -> None:
    cfg = Config.from_env()
    db_path = cfg.db_path

    if not os.path.exists(db_path):
        print("нет данных")
        return

    store = MetricsStore(db_path)
    try:
        # Пусто = нет ни сессий, ни ходов.
        if store.total_sessions() == 0 and not store.intent_distribution():
            print("нет данных")
            return
        print(format_report(store))
    finally:
        store.close()


if __name__ == "__main__":
    main()
