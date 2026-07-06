"""Оценка качества NLU: accuracy + per-intent accuracy + матрица ошибок.

Запуск:  python -m va.eval
Грузит размеченный датасет eval/intents_labeled.jsonl, берёт классификатор по
Config.from_env() (дефолт — офлайн rule-бэкенд, ключ не нужен), считает и печатает:
  - общую accuracy;
  - accuracy по каждому намерению;
  - матрицу ошибок (confusion matrix) текстовой таблицей.

Офлайн по умолчанию. VA_NLU_BACKEND=claude (+ключ) → прогон на живом Claude.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from va.config import Config
from va.models import Intent
from va.nlu import get_classifier

# Порядок намерений в отчёте/матрице.
_INTENTS: list[str] = [i.value for i in Intent]

# eval/intents_labeled.jsonl относительно корня проекта (родитель пакета va/).
_DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "eval" / "intents_labeled.jsonl"


def load_dataset(path: str | os.PathLike | None = None) -> list[dict]:
    """Читает jsonl-датасет [{"text","intent"}, ...]. Пустые строки пропускает."""
    p = Path(path) if path else _DEFAULT_DATASET
    rows: list[dict] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def evaluate(classifier, dataset: list[dict]) -> dict:
    """Прогоняет классификатор по датасету, возвращает метрики + матрицу.

    Возврат: {
      "total", "correct", "accuracy",
      "per_intent": {intent: {"total","correct","accuracy"}},
      "confusion": {true_intent: {pred_intent: count}},
      "predictions": [(text, true, pred), ...],
    }
    """
    confusion = {t: {p: 0 for p in _INTENTS} for t in _INTENTS}
    per_total = {t: 0 for t in _INTENTS}
    per_correct = {t: 0 for t in _INTENTS}
    predictions = []
    correct = 0

    for row in dataset:
        text = row["text"]
        true = row["intent"]
        result = classifier.classify(text)
        pred = result.intent.value
        predictions.append((text, true, pred))

        # неизвестная метка в датасете — защищаемся
        if true not in confusion:
            confusion[true] = {p: 0 for p in _INTENTS}
            per_total.setdefault(true, 0)
            per_correct.setdefault(true, 0)
        if pred not in confusion[true]:
            confusion[true][pred] = 0

        confusion[true][pred] += 1
        per_total[true] += 1
        if pred == true:
            per_correct[true] += 1
            correct += 1

    total = len(dataset)
    per_intent = {
        t: {
            "total": per_total[t],
            "correct": per_correct[t],
            "accuracy": (per_correct[t] / per_total[t]) if per_total[t] else 0.0,
        }
        for t in per_total
    }
    return {
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "per_intent": per_intent,
        "confusion": confusion,
        "predictions": predictions,
    }


def format_confusion(confusion: dict, intents: list[str] | None = None) -> str:
    """Рисует матрицу ошибок текстовой таблицей (строки=истина, столбцы=предсказание)."""
    labels = intents or _INTENTS
    # короткие заголовки столбцов, чтобы таблица помещалась
    short = {name: name[:5] for name in labels}
    col_w = 6
    head = " " * 14 + "".join(f"{short[c]:>{col_w}}" for c in labels)
    lines = ["Confusion matrix (строки = истина, столбцы = предсказание):", head]
    for t in labels:
        row = confusion.get(t, {})
        cells = "".join(f"{row.get(c, 0):>{col_w}}" for c in labels)
        lines.append(f"{t:<14}{cells}")
    return "\n".join(lines)


def format_report(metrics: dict, backend_name: str) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append(f"NLU EVAL  ·  backend = {backend_name}")
    lines.append("=" * 60)
    lines.append(
        f"Общая accuracy: {metrics['accuracy']:.3f} "
        f"({metrics['correct']}/{metrics['total']})"
    )
    lines.append("")
    lines.append("Accuracy по намерениям:")
    for intent in _INTENTS:
        pi = metrics["per_intent"].get(intent)
        if not pi or pi["total"] == 0:
            continue
        lines.append(
            f"  {intent:<14} {pi['accuracy']:.3f}  ({pi['correct']}/{pi['total']})"
        )
    lines.append("")
    lines.append(format_confusion(metrics["confusion"]))
    return "\n".join(lines)


def main() -> None:
    cfg = Config.from_env()
    classifier = get_classifier(cfg)
    dataset = load_dataset()
    metrics = evaluate(classifier, dataset)
    print(format_report(metrics, classifier.name))


if __name__ == "__main__":
    main()
