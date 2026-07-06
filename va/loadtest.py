"""Мини load-replay смоук (правка Мартина №3) — закрывает пробел БКС
«эксплуатация диалоговых систем под нагрузкой».

Прогоняет N диалогов-реплеев вперемешку по разным user_id, замеряет латентность
(p50/p95), проверяет что процесс НЕ падает и что слоты НЕ протекают между сессиями
(изоляция user_id). Это смоук, а не нагрузочный фреймворк.

Запуск: python -m va.loadtest   (офлайн, rule+template; без ключа и без денег)
"""
from __future__ import annotations

import os
import statistics
import tempfile
import time

from va.config import Config
from va.engine import Engine

# Набор реплик-реплеев (перемешаем по пользователям)
SCRIPTS = [
    ["привет", "хочу записаться", "стрижка", "12.07", "Иван", "да"],
    ["сколько стоит массаж", "спасибо"],
    ["статус заказа 1002"],
    ["позовите оператора"],
    ["бла бла непонятно", "ещё непонятнее"],
    ["запишите на маникюр", "13.07", "Мария", "да"],
]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = (len(values) - 1) * p
    f = int(k)
    c = min(f + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


def run(n: int = 200) -> int:
    # временная БД метрик, офлайн-бэкенды
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    cfg = Config.from_env()
    # ЖЁСТКО форсируем офлайн-бэкенды: смоук НИКОГДА не должен делать платных
    # вызовов, даже если в окружении выставлен claude (VA_*_BACKEND=claude).
    cfg.nlu_backend = "rule"
    cfg.llm_backend = "template"
    cfg.db_path = tmp.name
    engine = Engine(cfg)

    latencies: list[float] = []
    crashes = 0
    turns_done = 0

    # интерливинг: крутим скрипты по кругу, каждый — свой user_id, вперемешку
    i = 0
    while turns_done < n:
        script = SCRIPTS[i % len(SCRIPTS)]
        user_id = f"user-{i % 13}"  # 13 параллельных «пользователей»
        for line in script:
            t0 = time.time()
            try:
                engine.process_turn(user_id, line)
            except Exception as e:  # noqa: BLE001
                crashes += 1
                print(f"[CRASH] user={user_id} line={line!r}: {e}")
            latencies.append((time.time() - t0) * 1000.0)
            turns_done += 1
            if turns_done >= n:
                break
        i += 1

    # проверка изоляции сессий: два booking вперемешку, слоты не смешиваются
    e2 = Engine(cfg)
    e2.process_turn("A", "хочу записаться")
    e2.process_turn("A", "стрижка")
    e2.process_turn("B", "хочу записаться")
    e2.process_turn("B", "массаж")
    state_a = e2._states["A"]
    state_b = e2._states["B"]
    iso_ok = state_a.slots.get("service") != state_b.slots.get("service")

    p50 = _percentile(latencies, 0.50)
    p95 = _percentile(latencies, 0.95)

    print("=== LOAD-REPLAY СМОУК ===")
    print(f"ходов прогнано:      {turns_done}")
    print(f"падений (crashes):   {crashes}")
    print(f"латентность p50:     {p50:.2f} мс")
    print(f"латентность p95:     {p95:.2f} мс")
    print(f"латентность max:     {max(latencies):.2f} мс")
    print(f"изоляция сессий:     {'OK (слоты не протекают)' if iso_ok else 'ПРОВАЛ (слоты смешались!)'}")
    ok = crashes == 0 and iso_ok
    print(f"ИТОГ:                {'ЗЕЛЁНЫЙ' if ok else 'КРАСНЫЙ'}")
    try:
        os.unlink(tmp.name)
    except OSError:
        pass
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run())
