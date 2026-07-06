"""TemplateResponder — детерминированный офлайн-бэкенд генеративного слоя.

Работает без ключа и без сети: цены и услуги берутся напрямую из базы знаний
(va.kb). Главный guardrail здесь тот же, что и у живого Claude-пути: НИКОГДА не
выдумывать цену. Если услуга не найдена в прайсе — честно зовём оператора.
"""
from __future__ import annotations

from va import kb as kbmod
from va.llm.base import GenResult, Responder
from va.models import Intent

# Слова-триггеры общего вопроса про цены/услуги («что у вас есть», «прайс» и т.п.)
_GENERAL_KEYWORDS = (
    "услуг",
    "прайс",
    "перечень",
    "список",
    "расценк",
    "что есть",
    "чем занима",
    "все цены",
)

_OPERATOR_MSG = "Не нашёл такую услугу в прайсе, зову оператора."

# Короткие вежливые шаблоны для НЕ-pricing намерений.
_TEMPLATES = {
    Intent.GREETING: "Здравствуйте! Я виртуальный помощник. Чем могу помочь?",
    Intent.BOOKING: "Хорошо, оформим запись. Подскажите, пожалуйста, детали.",
    Intent.ORDER_STATUS: "Уточните, пожалуйста, номер вашего заказа.",
    Intent.HANDOFF: "Конечно, передаю ваш вопрос оператору.",
    Intent.FALLBACK: "Извините, я не совсем понял. Можете переформулировать?",
}


class TemplateResponder(Responder):
    """Офлайн-стаб генеративного слоя: детерминированные ответы по KB."""

    name = "template"

    def generate(
        self,
        intent: Intent,
        slots: dict,
        kb: str,
        user_text: str,
        context: dict | None = None,
    ) -> GenResult:
        if intent == Intent.PRICING:
            return self._pricing(user_text)
        return GenResult(_TEMPLATES.get(intent, _TEMPLATES[Intent.FALLBACK]))

    # --- pricing ---
    def _pricing(self, user_text: str) -> GenResult:
        text = (user_text or "").lower()

        # 1) Явно упомянута известная услуга (в т.ч. в падеже) → цена/длительность из KB.
        service = kbmod.match_service(text)
        if service is not None:
            info = kbmod.SERVICES[service]
            return GenResult(
                f"Услуга «{service}»: {info['price']} руб., "
                f"длительность {info['duration_min']} мин."
            )

        # 2) Общий вопрос про цены/услуги → перечислить всё из KB.
        if any(kw in text for kw in _GENERAL_KEYWORDS):
            lines = ["Наши услуги и цены:"]
            for name, info in kbmod.SERVICES.items():
                lines.append(
                    f"— {name}: {info['price']} руб. "
                    f"({info['duration_min']} мин.)"
                )
            return GenResult("\n".join(lines))

        # 3) Услуга не найдена / данных нет → оператор, БЕЗ выдуманной цены.
        #    Это деферал, а не решение → resolved=False (метрика не завышается).
        return GenResult(_OPERATOR_MSG, resolved=False)
