"""
Модуль формування персоналізованих профілів користувачів.

Об'єднує історію команд, поведінкові шаблони,
байєсівські прогнози та персоналізовані рекомендації.
Модуль працює в режимі читання бази даних
та не здійснює керування пристроями.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import joinedload

import database
from behavior_learning import detect_patterns, load_observations
from behavior_prediction import predict_patterns
from decision_engine import (
    Decision,
    evaluate_predictions,
    recommendation_signature,
)

UNKNOWN_NAMES = {"гість", "guest", "невідомий спікер", "unknown", "unknown speaker", "локальний користувач"}


@dataclass(frozen=True)
class UserInfo:
    id: int
    name: str
    role: str


@dataclass
class ProfileSnapshot:
    user: UserInfo
    history: list[dict[str, Any]] = field(default_factory=list)
    total_commands: int = 0
    patterns: list[Any] = field(default_factory=list)
    predictions: list[Any] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    mode: str = "real"
    feedback_today: dict[str, bool] = field(default_factory=dict)
    observations_total: int = 0


def registered_users() -> list[UserInfo]:
    # Отримання списку користувачів без гостьових та анонімних профілів.
    with database.SessionLocal() as session:
        rows = session.scalars(
            select(database.Speaker)
            .where(database.Speaker.is_guest.is_(False))
            .order_by(database.Speaker.name.asc())
        ).all()
        return [
            UserInfo(int(row.id), row.name, row.role or "user")
            for row in rows if row.name.strip().casefold() not in UNKNOWN_NAMES
        ]


def _db_path() -> str:
    # Отримання шляху до поточної бази даних SQLite.
    if database.engine.dialect.name != "sqlite":
        raise RuntimeError("Аналітика поведінки наразі використовує SQLite; PostgreSQL поки не підтримується.")
    path = database.engine.url.database
    if not path or path == ":memory:":
        raise RuntimeError("Для аналітики потрібна файлова SQLite-база даних.")
    return path


def recommendation_key(decision: Decision) -> str:
    return recommendation_signature(decision)


def _feedback_key(name: str, row: database.Prediction, evidence: dict[str, Any]) -> str:
    return json.dumps(
        [name, row.predicted_room or "", row.predicted_device or "",
         row.predicted_intent or "", evidence.get("typical_time", ""),
         sorted(evidence.get("weekdays", []) or [])],
        ensure_ascii=False,
    )


def _parse_json(value: str | None) -> dict[str, Any]:
    try:
        data = json.loads(value or "{}")
        return data if isinstance(data, dict) else {}
    except (ValueError, TypeError):
        return {}


def _command_history(user_id: int, limit: int) -> tuple[int, list[dict[str, Any]]]:
    with database.SessionLocal() as session:
        from sqlalchemy import func
        total = session.scalar(select(func.count(database.Command.id)).where(
            database.Command.speaker_id == user_id
        )) or 0
        rows = session.scalars(
            select(database.Command)
            .options(joinedload(database.Command.device), joinedload(database.Command.room))
            .where(database.Command.speaker_id == user_id)
            .order_by(database.Command.created_at.desc(), database.Command.id.desc())
            .limit(limit)
        ).all()
        results = []
        for row in rows:
            is_test = any(
                str(s or "").strip().lower() == "synthetic"
                or str(s or "").strip().lower().startswith("synthetic_")
                or "synthetic_behavior_generator" in str(s or "").lower()
                for s in (row.initiated_by, row.trigger_type,
                          row.execution_status, row.classification_source)
            )
            results.append({
                "date": row.created_at,
                "text": row.raw_text,
                "action": row.requested_action or row.intent or "—",
                "room": row.room.name if row.room else "—",
                "device": row.device.name if row.device else "—",
                "status": row.execution_status or "—",
                "synthetic": is_test,
            })
        return int(total), results


def _get_feedback_today(user: UserInfo, *, demo_mode: bool) -> dict[str, bool]:
    # Отримання відповідей користувача на рекомендації за поточну добу UTC.
    with database.SessionLocal() as session:
        today = datetime.now(timezone.utc).date()
        rows = session.scalars(
            select(database.Prediction)
            .where(database.Prediction.speaker_id == user.id)
            .where(database.Prediction.was_confirmed.is_not(None))
            .where(database.Prediction.created_at >= datetime(today.year, today.month, today.day))
            .order_by(database.Prediction.created_at.desc())
        ).all()
        feedback: dict[str, bool] = {}
        for row in rows:
            if not row.created_at or row.created_at.date() != today:
                continue
            evidence = _parse_json(row.evidence)
            if bool(evidence.get("demo_mode", False)) != demo_mode:
                continue
            key = _feedback_key(user.name, row, evidence)
            feedback.setdefault(key, bool(row.was_confirmed))
        return feedback


def load_profile(user: UserInfo, *, history_limit: int = 40) -> ProfileSnapshot:
    # Формування персоналізованого профілю окремого користувача.
    total, history = _command_history(user.id, history_limit)
    snapshot = ProfileSnapshot(user=user, total_commands=total, history=history)

    # Незалежний аналіз поведінкових даних кожного користувача.
    observations = load_observations(_db_path(), include_synthetic=True,
                                     include_failed=False, speaker=user.name)
    test_events = [item for item in observations if item.is_synthetic]
    real_events = [item for item in observations if not item.is_synthetic]

    # За наявності синтетичних спостережень використовується демонстраційний режим.
    # За їх відсутності аналізуються реальні поведінкові дані.
    snapshot.mode = "demo" if test_events else "real"
    selected = test_events if snapshot.mode == "demo" else real_events
    snapshot.observations_total = len(selected)
    snapshot.patterns = detect_patterns(selected)
    snapshot.predictions = predict_patterns(selected)
    snapshot.decisions = evaluate_predictions(
        snapshot.predictions,
        demo_mode=snapshot.mode == "demo",
        include_non_recommendations=False,
    )
    snapshot.feedback_today = _get_feedback_today(
        user, demo_mode=snapshot.mode == "demo"
    )
    return snapshot
