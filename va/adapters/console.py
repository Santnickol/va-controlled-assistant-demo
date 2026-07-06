"""Консольный адаптер — чат с ботом в терминале (офлайн-демо без Telegram).

Запуск: python -m va.console
Живой Claude: VA_NLU_BACKEND=claude VA_LLM_BACKEND=claude ANTHROPIC_API_KEY=... python -m va.console
"""
from __future__ import annotations

from va.config import Config
from va.engine import Engine


BANNER = """\
=== Виртуальный ассистент (демо) ===
Я помогу: записаться на услугу, узнать статус заказа, цены, позвать оператора.
Команды: 'выход' — закончить, 'отмена' — сбросить текущий сценарий.
Бэкенды: NLU={nlu}, LLM={llm}
------------------------------------"""


def run() -> None:
    cfg = Config.from_env()
    engine = Engine(cfg)
    print(BANNER.format(nlu=cfg.nlu_backend, llm=cfg.llm_backend))
    user_id = "console-user"
    while True:
        try:
            text = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nПока!")
            break
        if not text:
            continue
        if text.lower() in {"выход", "exit", "quit"}:
            print("Пока!")
            break
        reply = engine.process_turn(user_id, text)
        tag = ""
        if reply.escalated:
            tag = "  [эскалация→оператор]"
        elif reply.resolved:
            tag = "  [решено]"
        print(f"Бот: {reply.text}{tag}")


if __name__ == "__main__":
    run()
