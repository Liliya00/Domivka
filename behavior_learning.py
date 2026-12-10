# Модуль виявлення та статистичного аналізу поведінкових шаблонів користувачів.

from __future__ import annotations

import argparse
import math
import os
import sqlite3
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "domivko.db")

WEEKDAYS_UK = (
    "понеділок", "вівторок", "середа", "четвер",
    "п’ятниця", "субота", "неділя",
)


@dataclass
class Observation:
    command_id: int
    speaker: str
    room: str
    device: str
    action: str
    timestamp: datetime
    is_synthetic: bool


@dataclass
class BehaviorPattern:
    speaker: str
    room: str
    device: str
    action: str
    time_start: str
    time_end: str
    typical_time: str
    weekdays: list[str]
    observations: int
    distinct_dates: int
    average_per_week: Optional[float]
    regularity: str
    time_std_minutes: float
    synthetic_observations: int
    real_observations: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_datetime(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        # Збереження початкового часу запису без перетворення часового поясу.
        return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed
    except (TypeError, ValueError):
        return None


def _is_synthetic(row: sqlite3.Row) -> bool:
    """Визначення синтетичних записів за метаданими команд."""
    markers = (
        row["initiated_by"],
        row["trigger_type"],
        row["execution_status"],
        row["classification_source"],
    )
    normalized = [str(value or "").strip().lower() for value in markers]
    return any(
        value == "synthetic"
        or value.startswith("synthetic_")
        or "synthetic_behavior_generator" in value
        for value in normalized
    )


def load_observations(
    db_path: str = DEFAULT_DB_PATH,
    *,
    include_synthetic: bool = False,
    include_failed: bool = False,
    speaker: Optional[str] = None,
) -> list[Observation]:
    """
Завантаження історії команд із бази даних.

За замовчуванням синтетичні та невдалі команди виключаються.
Синтетичні записи можуть бути включені для тестування алгоритму.
"""
    if not os.path.isfile(db_path):
        raise FileNotFoundError(f"Базу даних SQLite не знайдено: {db_path}")

    connection = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        query = """
            SELECT
                c.id AS command_id,
                COALESCE(s.name, 'Невідомий спікер') AS speaker,
                COALESCE(r.name, 'Невідома кімната') AS room,
                COALESCE(d.name, c.intent, 'Невідомий пристрій') AS device,
                COALESCE(
                    NULLIF(c.requested_action, ''),
                    NULLIF(c.intent, ''),
                    NULLIF(c.normalized_text, ''),
                    c.raw_text
                ) AS action,
                c.created_at,
                c.initiated_by,
                c.trigger_type,
                c.execution_status,
                c.classification_source
            FROM commands c
            LEFT JOIN speakers s ON s.id = c.speaker_id
            LEFT JOIN rooms r ON r.id = c.room_id
            LEFT JOIN devices d ON d.id = c.device_id
            WHERE c.created_at IS NOT NULL
        """
        params: list[Any] = []
        if not include_failed:
            # Відбір спостережень за статусом виконання команди.
            # Синтетичні записи додатково фільтруються параметром include_synthetic.
            query += " AND c.execution_status IN ('executed', 'success', 'already_in_state', 'synthetic')"
        if speaker:
            query += " AND s.name = ?"
            params.append(speaker)
        query += " ORDER BY c.created_at, c.id"

        rows = connection.execute(query, params).fetchall()
        observations: list[Observation] = []
        for row in rows:
            synthetic = _is_synthetic(row)
            if synthetic and not include_synthetic:
                continue
            timestamp = _parse_datetime(row["created_at"])
            if timestamp is None:
                continue
            observations.append(
                Observation(
                    command_id=int(row["command_id"]),
                    speaker=str(row["speaker"]),
                    room=str(row["room"]),
                    device=str(row["device"]),
                    action=str(row["action"] or "Невизначена дія").strip(),
                    timestamp=timestamp,
                    is_synthetic=synthetic,
                )
            )
        return observations
    finally:
        connection.close()


def _minutes_since_midnight(value: datetime) -> int:
    return value.hour * 60 + value.minute


def _format_time(minutes: float) -> str:
    value = int(round(minutes)) % (24 * 60)
    return f"{value // 60:02d}:{value % 60:02d}"


def _circular_distance(a: int, b: int) -> int:
    direct = abs(a - b)
    return min(direct, 1440 - direct)


def _cluster_by_time(
    observations: list[Observation],
    tolerance_minutes: int,
) -> list[list[Observation]]:
    """
    Детермінована кластеризація спостережень за часом доби.
    Події групуються за відстанню до поточної медіани кластера
    в межах заданого часового допуску.
    """
    ordered = sorted(observations, key=lambda item: _minutes_since_midnight(item.timestamp))
    clusters: list[list[Observation]] = []
    for observation in ordered:
        minute = _minutes_since_midnight(observation.timestamp)
        best_cluster = None
        best_distance = None
        for cluster in clusters:
            center = int(statistics.median(
                _minutes_since_midnight(item.timestamp) for item in cluster
            ))
            distance = _circular_distance(minute, center)
            if distance <= tolerance_minutes and (
                best_distance is None or distance < best_distance
            ):
                best_cluster, best_distance = cluster, distance
        if best_cluster is None:
            clusters.append([observation])
        else:
            best_cluster.append(observation)
    return clusters


def _regularity(
    observations: list[Observation],
    time_std_minutes: float,
) -> str:
    dates = {item.timestamp.date() for item in observations}
    # Повторення дії протягом одного дня не свідчить про сформовану звичку.
    if len(dates) < 3:
        return "низька"
    if len(observations) >= 8 and len(dates) >= 5 and time_std_minutes <= 30:
        return "висока"
    if len(observations) >= 4 and len(dates) >= 3 and time_std_minutes <= 60:
        return "середня"
    return "низька"


def _pattern_from_cluster(
    cluster: list[Observation],
    *,
    interval_radius_minutes: int,
) -> BehaviorPattern:
    minutes = [_minutes_since_midnight(item.timestamp) for item in cluster]
    # Циклічне середнє враховує перехід через 00:00
    radians = [minute * 2 * math.pi / 1440 for minute in minutes]
    sin_mean = sum(math.sin(value) for value in radians) / len(radians)
    cos_mean = sum(math.cos(value) for value in radians) / len(radians)
    typical = (math.atan2(sin_mean, cos_mean) * 1440 / (2 * math.pi)) % 1440
    distances = [_circular_distance(minute, int(round(typical)) % 1440) for minute in minutes]
    time_std = statistics.pstdev(distances) if len(distances) > 1 else 0.0

    # Формування типового часового інтервалу з мінімальним радіусом 15 хвилин.
    radius = max(15, min(interval_radius_minutes, int(round(time_std * 1.5))))
    start = (typical - radius) % 1440
    end = (typical + radius) % 1440

    dates = sorted({item.timestamp.date() for item in cluster})
    observed_span_days = max(1, (dates[-1] - dates[0]).days + 1) if dates else 1
    # Середня тижнева частота обчислюється за наявності щонайменше 7 днів історії кластера.
    average_per_week = (
        round(len(cluster) * 7.0 / observed_span_days, 2)
        if observed_span_days >= 7 else None
    )
    weekday_counts = Counter(item.timestamp.weekday() for item in cluster)
    weekdays = [
        WEEKDAYS_UK[day] for day in range(7)
        if weekday_counts[day] > 0
    ]

    first = cluster[0]
    return BehaviorPattern(
        speaker=first.speaker,
        room=first.room,
        device=first.device,
        action=first.action,
        time_start=_format_time(start),
        time_end=_format_time(end),
        typical_time=_format_time(typical),
        weekdays=weekdays,
        observations=len(cluster),
        distinct_dates=len(dates),
        average_per_week=average_per_week,
        regularity=_regularity(cluster, time_std),
        time_std_minutes=round(time_std, 1),
        synthetic_observations=sum(item.is_synthetic for item in cluster),
        real_observations=sum(not item.is_synthetic for item in cluster),
    )


def detect_patterns(
    observations: list[Observation],
    *,
    time_tolerance_minutes: int = 45,
    interval_radius_minutes: int = 45,
    min_observations: int = 3,
) -> list[BehaviorPattern]:
    # Виявлення повторюваних поведінкових шаблонів за мовцем, кімнатою, пристроєм та дією.
    # Для реальних і синтетичних даних застосовується однаковий алгоритм аналізу.
    grouped: dict[tuple[str, str, str, str], list[Observation]] = defaultdict(list)
    for item in observations:
        key = (item.speaker, item.room, item.device, item.action)
        grouped[key].append(item)

    patterns: list[BehaviorPattern] = []
    for group in grouped.values():
        for cluster in _cluster_by_time(group, time_tolerance_minutes):
            if len(cluster) < min_observations:
                continue
            patterns.append(
                _pattern_from_cluster(
                    cluster,
                    interval_radius_minutes=interval_radius_minutes,
                )
            )

    return sorted(
        patterns,
        key=lambda pattern: (
            {"висока": 0, "середня": 1, "низька": 2}[pattern.regularity],
            -pattern.observations,
            pattern.speaker,
            pattern.typical_time,
        ),
    )


def generate_report(
    patterns: list[BehaviorPattern],
    *,
    data_mode: str,
    total_observations: int,
) -> str:
    #Формування текстового звіту про виявлені поведінкові шаблони.
    title = "ЗВІТ ПРО ВИЯВЛЕНІ ПОВЕДІНКОВІ ШАБЛОНИ — «ДОМІВКА»"
    lines = [
        title,
        "=" * len(title),
        f"Режим даних: {data_mode}",
        f"Команд у вибірці: {total_observations}",
        f"Знайдено шаблонів: {len(patterns)}",
        "",
    ]
    if not patterns:
        lines.append(
            "Поки недостатньо повторюваних спостережень. "
            "Потрібно щонайменше 3 події для однієї дії."
        )
        return "\n".join(lines)

    for pattern in patterns:
        lines.extend([
            f"Спікер: {pattern.speaker}",
            f"Дія: {pattern.action} — {pattern.device}, кімната «{pattern.room}».",
            f"Типовий час: {pattern.time_start}–{pattern.time_end} "
            f"(центр інтервалу: {pattern.typical_time}).",
            f"Дні: {', '.join(pattern.weekdays)}.",
            f"Регулярність: {pattern.regularity}.",
            f"Кількість спостережень: {pattern.observations} "
            f"({pattern.real_observations} реальних, "
            f"{pattern.synthetic_observations} синтетичних).",
            f"Різних дат: {pattern.distinct_dates}; "
            + (
                f"середня частота: {pattern.average_per_week:.2f} події/тиждень."
                if pattern.average_per_week is not None
                else "середня частота: недостатньо даних (історія коротша за 7 днів)."
            ),
            f"Розкид часу: {pattern.time_std_minutes:.1f} хв.",
            "",
        ])
    lines.append(
        "Примітка: регулярність — евристична статистична оцінка, "
        "а не гарантія майбутньої дії. Перед автоматичним виконанням "
        "небезпечних або енерговитратних дій потрібні окремі правила безпеки."
    )
    return "\n".join(lines)


def analyze_database(
    db_path: str = DEFAULT_DB_PATH,
    *,
    include_synthetic: bool = False,
    include_failed: bool = False,
    speaker: Optional[str] = None,
    time_tolerance_minutes: int = 45,
    min_observations: int = 3,
) -> tuple[list[BehaviorPattern], str]:
    observations = load_observations(
        db_path,
        include_synthetic=include_synthetic,
        include_failed=include_failed,
        speaker=speaker,
    )
    patterns = detect_patterns(
        observations,
        time_tolerance_minutes=time_tolerance_minutes,
        min_observations=min_observations,
    )
    mode = "реальні + синтетичні (тестовий режим)" if include_synthetic else "лише реальні"
    report = generate_report(
        patterns,
        data_mode=mode,
        total_observations=len(observations),
    )
    return patterns, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Аналіз поведінкових шаблонів «Домівки».")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Шлях до SQLite-БД.")
    parser.add_argument("--speaker", help="Аналізувати лише вказаного спікера.")
    parser.add_argument(
        "--include-synthetic",
        action="store_true",
        help="Додати синтетичні записи для тестування алгоритму.",
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="Включити невдалі/відхилені команди (за замовчуванням виключені).",
    )
    parser.add_argument("--min-observations", type=int, default=3)
    parser.add_argument("--time-tolerance", type=int, default=45)
    parser.add_argument("--output", help="Необов'язково: зберегти звіт у текстовий файл.")
    args = parser.parse_args()

    _, report = analyze_database(
        args.db,
        include_synthetic=args.include_synthetic,
        include_failed=args.include_failed,
        speaker=args.speaker,
        time_tolerance_minutes=args.time_tolerance,
        min_observations=args.min_observations,
    )
    print(report)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as file:
            file.write(report + "\n")
        print(f"\nЗвіт збережено: {args.output}")


if __name__ == "__main__":
    main()
