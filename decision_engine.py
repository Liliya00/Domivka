"""
Модуль прийняття рішень на основі байєсівських прогнозів поведінки.

Формування обґрунтованих персоналізованих рекомендацій
та збереження зворотного зв'язку без фізичного керування пристроями.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Iterable

from sqlalchemy import select
from database import SessionLocal, Speaker, Prediction, LearningEvent, utc_now


class DecisionKind(str, Enum):
    INSUFFICIENT_DATA = "insufficient_data"
    TEST_DATA_ONLY = "test_data_only"
    NO_RECOMMENDATION = "no_recommendation"
    SUGGEST = "suggest"
    CONFIRM = "confirm"


@dataclass(frozen=True)
class DecisionPolicy:
    """Порогові параметри політики формування рекомендацій."""
    suggest_probability: float = 0.50
    confirm_probability: float = 0.80
    min_real_observations: int = 3
    max_credible_interval_width: float = 0.60
    require_real_data: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.suggest_probability <= 1:
            raise ValueError("suggest_probability має бути в межах 0..1")
        if not 0 <= self.confirm_probability <= 1:
            raise ValueError("confirm_probability має бути в межах 0..1")
        if self.suggest_probability > self.confirm_probability:
            raise ValueError("Поріг рекомендації не може перевищувати поріг підтвердження")
        if self.min_real_observations < 1:
            raise ValueError("min_real_observations має бути не менше 1")
        if not 0 <= self.max_credible_interval_width <= 1:
            raise ValueError("max_credible_interval_width має бути в межах 0..1")


@dataclass
class Decision:
    speaker: str
    room: str
    device: str
    action: str
    typical_time: str
    weekdays: list[str]
    probability: float
    credible_interval_95: tuple[float, float]
    kind: DecisionKind
    title: str
    message: str
    rationale: list[str]
    real_observations: int
    synthetic_observations: int
    successes: int
    opportunities: int
    prediction_id: int | None = None
    demo_mode: bool = False

    @property
    def requires_confirmation(self) -> bool:
        return self.kind in {DecisionKind.SUGGEST, DecisionKind.CONFIRM}

    @property
    def actionable_recommendation(self) -> bool:
        return self.requires_confirmation


def _get(source: Any, key: str, default: Any = None) -> Any:
    return source.get(key, default) if isinstance(source, dict) else getattr(source, key, default)


def decide(prediction: Any, policy: DecisionPolicy | None = None, *, demo_mode: bool = False) -> Decision:
    """Оцінювання прогнозу з урахуванням політики прийняття рішень та режиму роботи."""
    policy = policy or DecisionPolicy()
    speaker = str(_get(prediction, "speaker", "Невідомий спікер"))
    room = str(_get(prediction, "room", "Невідома кімната"))
    device = str(_get(prediction, "device", "Невідомий пристрій"))
    action = str(_get(prediction, "action", "Невизначена дія"))
    typical_time = str(_get(prediction, "typical_time", "не визначено"))
    weekdays = list(_get(prediction, "weekdays", []) or [])
    probability = min(1.0, max(0.0, float(_get(prediction, "probability", 0.0) or 0.0)))
    raw_interval = _get(prediction, "credible_interval_95", (0.0, 1.0)) or (0.0, 1.0)
    try:
        low, high = float(raw_interval[0]), float(raw_interval[1])
    except (TypeError, ValueError, IndexError):
        low, high = 0.0, 1.0
    low, high = min(low, high), max(low, high)
    interval = (max(0.0, low), min(1.0, high))
    real_count = int(_get(prediction, "real_observations", 0) or 0)
    synthetic_count = int(_get(prediction, "synthetic_observations", 0) or 0)
    successes = int(_get(prediction, "successes", 0) or 0)
    opportunities = int(_get(prediction, "opportunities", 0) or 0)
    sufficiency = str(_get(prediction, "data_sufficiency", "недостатньо даних"))
    width = interval[1] - interval[0]
    rationale = [
        f"Оцінена ймовірність дії у часовому вікні: {probability:.1%}.",
        f"Спостереження у часовому вікні: {real_count} реальних, {synthetic_count} синтетичних.",
        f"Успішні дати: {successes} із {opportunities} календарних можливостей.",
        f"Достатність даних: {sufficiency}; 95% байєсівський інтервал: {interval[0]:.1%}–{interval[1]:.1%}.",
    ]

    def result(kind: DecisionKind, title: str, message: str) -> Decision:
        return Decision(speaker, room, device, action, typical_time, weekdays,
                        probability, interval, kind, title, message, list(rationale),
                        real_count, synthetic_count, successes, opportunities,
                        demo_mode=demo_mode)

    anonymous = speaker.strip().casefold() in {
        "невідомий спікер", "гість", "guest", "unknown speaker", "unknown"
    }
    if anonymous:
        return result(DecisionKind.TEST_DATA_ONLY, "Немає персонального профілю",
                      "Не формуємо персональну рекомендацію для невідомого спікера або узагальненого профілю гостя.")
    if policy.require_real_data and real_count == 0 and not demo_mode:
        return result(DecisionKind.TEST_DATA_ONLY, "Тестовий прогноз",
                      "Прогноз спирається лише на синтетичні дані. Він придатний для тестування, але не для персональної рекомендації.")
    if policy.require_real_data and synthetic_count > 0 and not demo_mode:
        return result(DecisionKind.TEST_DATA_ONLY, "Змішані дані — лише тест",
                      "У часовому вікні є синтетичні події. Для рекомендацій потрібно повторно побудувати прогноз лише на реальних даних (--data-mode real).")
    if (synthetic_count if demo_mode else real_count) < policy.min_real_observations or sufficiency == "недостатньо даних":
        return result(DecisionKind.INSUFFICIENT_DATA, "Поки недостатньо даних",
                      "Потрібно більше спостережень, перш ніж пропонувати цю дію користувачеві.")
    if width > policy.max_credible_interval_width:
        rationale.append("Інтервал невизначеності ширший за дозволений політикою поріг.")
        return result(DecisionKind.INSUFFICIENT_DATA, "Висока невизначеність",
                      "Оцінка поки надто невизначена. Персональну рекомендацію не показуємо.")
    if probability < policy.suggest_probability:
        return result(DecisionKind.NO_RECOMMENDATION, "Рекомендація не потрібна",
                      "Історія не дає достатніх підстав пропонувати цю дію в подібних умовах.")
    if probability >= policy.confirm_probability:
        return result(DecisionKind.CONFIRM, "Демонстраційна рекомендація" if demo_mode else "Персональна рекомендація",
                      f"За історією команд, дія «{action}» для «{device}» у кімнаті «{room}» характерна близько {typical_time}. Чи корисна така рекомендація?")
    return result(DecisionKind.SUGGEST, "Можлива дія (демо)" if demo_mode else "Можлива персональна дія",
                  f"Іноді ви виконуєте дію «{action}» для «{device}» у кімнаті «{room}» близько {typical_time}. Чи доречна така підказка?")


def evaluate_predictions(predictions: Iterable[Any], policy: DecisionPolicy | None = None,
                         *, include_non_recommendations: bool = True,
                         demo_mode: bool = False) -> list[Decision]:
    decisions = [decide(item, policy, demo_mode=demo_mode) for item in predictions]
    if not include_non_recommendations:
        decisions = [item for item in decisions if item.actionable_recommendation]
    return sorted(decisions, key=lambda item: (-item.probability, item.speaker, item.typical_time))


def save_decision(decision: Decision) -> int:
    """Збереження результату оцінювання прогнозу в базі даних."""
    evidence = {
        "decision_kind": decision.kind.value, "title": decision.title,
        "message": decision.message, "rationale": decision.rationale,
        "typical_time": decision.typical_time, "weekdays": decision.weekdays,
        "successes": decision.successes, "opportunities": decision.opportunities,
        "real_observations": decision.real_observations,
        "synthetic_observations": decision.synthetic_observations,
        "credible_interval_95": decision.credible_interval_95,
        "requires_confirmation": decision.requires_confirmation,
        "policy": "recommendation_only_no_device_execution",
        "demo_mode": decision.demo_mode,
    }
    with SessionLocal() as db:
        speaker = db.scalar(select(Speaker).where(Speaker.name == decision.speaker))
        row = Prediction(
            speaker_id=speaker.id if speaker else None,
            predicted_intent=decision.action[:150],
            predicted_device=decision.device[:100], predicted_room=decision.room[:100],
            probability=decision.probability, evidence=json.dumps(evidence, ensure_ascii=False),
            was_confirmed=None, created_at=utc_now(),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        decision.prediction_id = row.id
        return row.id


def record_feedback(prediction_id: int, accepted: bool) -> bool:
    """Збереження результату підтвердження або відхилення рекомендації."""
    with SessionLocal() as db:
        row = db.get(Prediction, int(prediction_id))
        if row is None:
            return False
        if row.was_confirmed is not None:
            return False  # Зворотний зв'язок зберігається лише один раз для кожного запису.
        try:
            evidence = json.loads(row.evidence or "{}")
        except (TypeError, ValueError):
            evidence = {}
        demo = bool(evidence.get("demo_mode", False))
        row.was_confirmed = bool(accepted)
        event = LearningEvent(
            speaker_id=row.speaker_id, command_id=row.command_id,
            event_type=("demo_recommendation_accepted" if accepted else "demo_recommendation_rejected")
                       if demo else ("recommendation_accepted" if accepted else "recommendation_rejected"),
            description=(f"Користувач {'підтвердив' if accepted else 'відхилив'} рекомендацію "
                         f"#{row.id}: {row.predicted_intent or 'дія'} — "
                         f"{row.predicted_device or 'пристрій'} ({row.predicted_room or 'кімната'}). "
                         "Цей запис не означає, що фізичну дію було виконано."),
            old_value=None,
            new_value=json.dumps({"prediction_id": row.id, "accepted": bool(accepted), "demo_mode": demo}, ensure_ascii=False),
            created_at=utc_now(),
        )
        db.add(event)
        db.commit()
        return True


def decision_to_dict(decision: Decision) -> dict[str, Any]:
    result = asdict(decision)
    result["kind"] = decision.kind.value
    result["requires_confirmation"] = decision.requires_confirmation
    return result


def format_decision(decision: Decision) -> str:
    """Формування текстового представлення рекомендації та її обґрунтування."""
    lines = [f"{decision.title} — {decision.speaker}", decision.message,
             f"Дія: {decision.action} | Пристрій: {decision.device} | Кімната: {decision.room}",
             f"Ймовірність: {decision.probability:.1%} | Типовий час: {decision.typical_time}",
             "Обґрунтування:"]
    lines.extend(f"• {item}" for item in decision.rationale)
    lines.append("Фізичну дію цим модулем не виконано.")
    return "\n".join(lines)


def recommendation_signature(decision: Decision) -> str:
    """Формування ідентифікатора рекомендації, незалежного від оціненої ймовірності."""
    return json.dumps(
        [decision.speaker, decision.room, decision.device, decision.action,
         decision.typical_time, sorted(decision.weekdays)],
        ensure_ascii=False,
    )


def submit_feedback(decision: Decision, accepted: bool, *, speaker_id: int) -> bool:
    """
Збереження зворотного зв'язку користувача щодо рекомендації.

Перед записом перевіряється наявність відповіді на відповідну
рекомендацію протягом поточної доби за UTC.
Фізичне керування пристроями не здійснюється.
"""
    if not decision.actionable_recommendation:
        raise ValueError("Відгук дозволено лише для сформованої рекомендації.")

    now = utc_now()
    today = now.date()
    signature = recommendation_signature(decision)
    evidence = {
        "decision_kind": decision.kind.value,
        "title": decision.title,
        "message": decision.message,
        "rationale": decision.rationale,
        "typical_time": decision.typical_time,
        "weekdays": decision.weekdays,
        "successes": decision.successes,
        "opportunities": decision.opportunities,
        "real_observations": decision.real_observations,
        "synthetic_observations": decision.synthetic_observations,
        "credible_interval_95": decision.credible_interval_95,
        "requires_confirmation": True,
        "policy": "feedback_only_no_device_execution",
        "demo_mode": bool(decision.demo_mode),
        "signature": signature,
    }

    with SessionLocal() as db:
        speaker = db.get(Speaker, int(speaker_id))
        if (speaker is None or bool(speaker.is_guest)
                or speaker.name != decision.speaker):
            raise ValueError("Невідповідність зареєстрованого користувача і рекомендації.")

        # Перевірка повторного надання зворотного зв'язку протягом поточної доби.
        prior = db.scalars(
            select(Prediction)
            .where(Prediction.speaker_id == speaker.id)
            .where(Prediction.was_confirmed.is_not(None))
            .where(Prediction.created_at >= datetime(today.year, today.month, today.day))
            .order_by(Prediction.created_at.desc())
        ).all()
        for item in prior:
            if item.created_at is None or item.created_at.date() != today:
                continue
            try:
                prior_evidence = json.loads(item.evidence or "{}")
            except (ValueError, TypeError):
                continue
            if not isinstance(prior_evidence, dict):
                continue
            if bool(prior_evidence.get("demo_mode", False)) != bool(decision.demo_mode):
                continue
            previous_signature = prior_evidence.get("signature")
            if not previous_signature:
                previous_signature = json.dumps(
                    [speaker.name, item.predicted_room or "", item.predicted_device or "",
                     item.predicted_intent or "", prior_evidence.get("typical_time", ""),
                     sorted(prior_evidence.get("weekdays", []) or [])],
                    ensure_ascii=False,
                )
            if previous_signature == signature:
                return False

        row = Prediction(
            speaker_id=speaker.id,
            predicted_intent=decision.action[:150],
            predicted_device=decision.device[:100],
            predicted_room=decision.room[:100],
            probability=decision.probability,
            evidence=json.dumps(evidence, ensure_ascii=False),
            was_confirmed=bool(accepted),
            created_at=now,
        )
        db.add(row)
        db.flush()
        db.add(LearningEvent(
            speaker_id=speaker.id,
            command_id=None,
            event_type=("demo_recommendation_accepted" if accepted else "demo_recommendation_rejected")
                       if decision.demo_mode else
                       ("recommendation_accepted" if accepted else "recommendation_rejected"),
            description=(f"Спікер {speaker.name} {'підтвердив' if accepted else 'відхилив'} "
                         f"рекомендацію #{row.id} щодо {decision.device} у кімнаті {decision.room}. "
                         "Фізичного виконання команди не було."),
            old_value=None,
            new_value=json.dumps({"prediction_id": row.id, "accepted": bool(accepted),
                                  "demo_mode": bool(decision.demo_mode)}, ensure_ascii=False),
            created_at=now,
        ))
        db.commit()
        decision.prediction_id = row.id
        return True
