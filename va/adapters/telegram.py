"""Telegram-адаптер (stretch). Тонкая обёртка: сообщение → Engine → ответ.

Запуск: TELEGRAM_BOT_TOKEN=... python -m va.run_telegram
Живой ИИ: добавить VA_NLU_BACKEND=claude VA_LLM_BACKEND=claude ANTHROPIC_API_KEY=...

Ядро (Engine) не зависит от Telegram — здесь только транспорт.
"""
from __future__ import annotations

import os

from va.config import Config
from va.engine import Engine


def run() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Нет TELEGRAM_BOT_TOKEN в окружении — задайте токен тест-бота от BotFather.")

    # Импорт здесь, чтобы офлайн-режим не требовал python-telegram-bot установленным.
    from telegram import Update
    from telegram.ext import Application, MessageHandler, ContextTypes, filters

    cfg = Config.from_env()
    engine = Engine(cfg)

    async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text:
            return
        user_id = str(update.effective_user.id)
        reply = engine.process_turn(user_id, update.message.text.strip())
        await update.message.reply_text(reply.text)

    async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(
            "Здравствуйте! Я демо-ассистент поддержки. Могу записать на услугу, "
            "показать статус заказа, цены или позвать оператора."
        )

    from telegram.ext import CommandHandler
    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", on_start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    print(f"Telegram-бот запущен (NLU={cfg.nlu_backend}, LLM={cfg.llm_backend}). Ctrl+C для остановки.")
    app.run_polling()


if __name__ == "__main__":
    run()
