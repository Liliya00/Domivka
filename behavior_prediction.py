"""
Модуль байєсівського прогнозування поведінки користувачів.

Оцінювання ймовірності виконання дії у визначеному часовому
контексті на основі бета-біноміальної моделі.

Модуль працює в режимі читання бази даних та поки що не виконує
команди керування пристроями.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from behavior_learning import (
    BehaviorPattern,
    Observation,
    DEFAULT_DB_PATH,
    WEEKDAYS_UK,
    detect_patterns,
    load_observations,
)

# Рівномірний апріорний розподіл Beta(1, 1).
PRIOR_ALPHA = 1.0
PRIOR_BETA = 1.0

@dataclass
class BayesianPrediction:
    speaker: str
    room: str
    device: str
    action: str
    typical_time: str
    weekdays: list[str]
    successes: int
    opportunities: int
    real_observations: int
    synthetic_observations: int
    posterior_alpha: float
    posterior_beta: float
    probability: float
    credible_interval_95: tuple[float, float]
    data_sufficiency: str
    interpretation: str


def _minutes(value: datetime) -> int:
    return value.hour * 60 + value.minute


def _time_to_minutes(value: str) -> int:
    hour, minute = value.split(":", 1)
    return int(hour) * 60 + int(minute)


def _circular_distance(a: int, b: int) -> int:
    distance = abs(a - b)
    return min(distance, 1440 - distance)


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    # Обчислення неповної бета-функції методом неперервного дробу за Numerical Recipes.
    max_iterations = 200
    epsilon = 3.0e-14
    tiny = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_quantile(probability: float, a: float, b: float) -> float:
    # Обчислення квантиля бета-розподілу методом бісекції без використання SciPy.
    low, high = 0.0, 1.0
    for _ in range(90):
        middle = (low + high) / 2.0
        if _regularized_incomplete_beta(middle, a, b) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _date_range(observations: list[Observation]) -> tuple[date, date] | None:
    if not observations:
        return None
    dates = [item.timestamp.date() for item in observations]
    return min(dates), max(dates)


def _eligible_dates(first: date, last: date, weekdays: set[int]) -> list[date]:
    result = []
    current = first
    while current <= last:
        if current.weekday() in weekdays:
            result.append(current)
        current += timedelta(days=1)
    return result


def _pattern_observations(
    pattern: BehaviorPattern,
    observations: list[Observation],
    window_minutes: int,
) -> list[Observation]:
    center = _time_to_minutes(pattern.typical_time)
    weekday_numbers = {i for i, name in enumerate(WEEKDAYS_UK) if name in pattern.weekdays}
    return [
        item for item in observations
        if item.speaker == pattern.speaker
        and item.room == pattern.room
        and item.device == pattern.device
        and item.action == pattern.action
        and item.timestamp.weekday() in weekday_numbers
        and _circular_distance(_minutes(item.timestamp), center) <= window_minutes
    ]


def predict_patterns(
    observations: list[Observation],
    *,
    window_minutes: int = 30,
    min_opportunities: int = 14,
    min_distinct_dates: int = 3,
    min_pattern_observations: int = 3,
) -> list[BayesianPrediction]:
    # Оцінювання ймовірностей виконання дій у часових вікнах виявлених поведінкових шаблонів.
    if window_minutes < 1 or window_minutes > 180:
        raise ValueError("window_minutes має бути в межах 1–180 хвилин")
    if not observations:
        return []

    span = _date_range(observations)
    assert span is not None
    first, last = span
    patterns = detect_patterns(
        observations,
        min_observations=min_pattern_observations,
    )
    predictions: list[BayesianPrediction] = []

    for pattern in patterns:
        weekday_numbers = {
            i for i, name in enumerate(WEEKDAYS_UK) if name in pattern.weekdays
        }
        opportunities_dates = _eligible_dates(first, last, weekday_numbers)
        matched = _pattern_observations(pattern, observations, window_minutes)
        success_dates = {item.timestamp.date() for item in matched}
        successes = sum(day in success_dates for day in opportunities_dates)
        opportunities = len(opportunities_dates)
        if opportunities == 0:
            continue

        alpha = PRIOR_ALPHA + successes
        beta = PRIOR_BETA + opportunities - successes
        mean = alpha / (alpha + beta)
        interval = (
            _beta_quantile(0.025, alpha, beta),
            _beta_quantile(0.975, alpha, beta),
        )
        distinct_dates = len(success_dates)
        if opportunities < min_opportunities or distinct_dates < min_distinct_dates:
            sufficiency = "недостатньо даних"
        elif opportunities >= 28 and distinct_dates >= 10:
            sufficiency = "відносно достатньо для тесту"
        else:
            sufficiency = "попередня оцінка"

        if sufficiency == "недостатньо даних":
            interpretation = "Не використовувати для автоматизації; потрібні додаткові спостереження."
        elif mean >= 0.8:
            interpretation = "Дія часто спостерігається в цьому часовому контексті; це ще не дозвіл на автозапуск."
        elif mean >= 0.5:
            interpretation = "Дія спостерігається помірно часто; доречніше запропонувати її користувачеві."
        else:
            interpretation = "Історія не дає сильних підстав очікувати дію в цьому вікні."

        predictions.append(BayesianPrediction(
            speaker=pattern.speaker,
            room=pattern.room,
            device=pattern.device,
            action=pattern.action,
            typical_time=pattern.typical_time,
            weekdays=pattern.weekdays,
            successes=successes,
            opportunities=opportunities,
            real_observations=sum(not item.is_synthetic for item in matched),
            synthetic_observations=sum(item.is_synthetic for item in matched),
            posterior_alpha=alpha,
            posterior_beta=beta,
            probability=mean,
            credible_interval_95=interval,
            data_sufficiency=sufficiency,
            interpretation=interpretation,
        ))

    return sorted(predictions, key=lambda item: (-item.probability, item.speaker, item.typical_time))


def format_report(predictions: list[BayesianPrediction], *, data_mode: str, window_minutes: int) -> str:
    title = "БАЙЄСІВСЬКИЙ ПРОГНОЗ ПОВЕДІНКИ — «ДОМІВКА»"
    lines = [
        title,
        "=" * len(title),
        f"Режим даних: {data_mode}",
        f"Часове вікно: ±{window_minutes} хвилин від типового часу шаблону",
        f"Початковий розподіл: Beta({PRIOR_ALPHA:g}, {PRIOR_BETA:g})",
        f"Знайдено прогнозів: {len(predictions)}",
        "",
    ]
    if not predictions:
        lines.append("Немає шаблонів для прогнозування. Потрібно більше повторюваних спостережень.")
    for p in predictions:
        low, high = p.credible_interval_95
        lines.extend([
            f"Спікер: {p.speaker}",
            f"Дія: {p.action} — {p.device}, кімната «{p.room}».",
            f"Контекст: {', '.join(p.weekdays)}; типовий час {p.typical_time}.",
            f"Спостереження в часовому вікні: {p.successes}/{p.opportunities} відповідних дат.",
            f"Дані, що потрапили у вікно: {p.real_observations} реальних, {p.synthetic_observations} синтетичних команд.",
            f"Апостеріорний розподіл: Beta({p.posterior_alpha:g}, {p.posterior_beta:g}).",
            f"Оцінена ймовірність: {p.probability:.1%}; 95% байєсівський інтервал: {low:.1%}–{high:.1%}.",
            f"Достатність даних: {p.data_sufficiency}.",
            f"Інтерпретація: {p.interpretation}",
            "",
        ])
    lines.extend([
        "ВАЖЛИВІ ОБМЕЖЕННЯ:",
        "1. Відсутність команди в календарний день тут вважається незафіксованою дією; система поки не знає, чи був користувач удома або чи була дія потрібна.",
        "2. Синтетичні записи придатні для перевірки логіки, але не доводять точність на реальних користувачах.",
        "3. Імовірність не є дозволом на виконання. Цей модуль лише читає БД і не керує пристроями.",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Байєсівське прогнозування поведінки «Домівки».")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Шлях до SQLite-БД.")
    parser.add_argument(
        "--data-mode", choices=("real", "synthetic", "all"), default="real",
        help="real — лише реальні; synthetic — лише синтетичні; all — обидва типи.",
    )
    parser.add_argument("--speaker", help="За бажанням обмежити аналіз одним спікером.")
    parser.add_argument("--window-minutes", type=int, default=30, help="Півширина часового вікна, хвилини (типово 30).")
    parser.add_argument("--min-opportunities", type=int, default=14, help="Мінімум календарних можливостей для оцінки достатності даних.")
    parser.add_argument("--min-distinct-dates", type=int, default=3, help="Мінімум дат з подією для оцінки достатності даних.")
    parser.add_argument("--output", help="Необов'язково: шлях до текстового звіту.")
    args = parser.parse_args()

    observations = load_observations(
        args.db,
        include_synthetic=True,
        include_failed=False,
        speaker=args.speaker,
    )
    # Виключення анонімних мовців та узагальнених гостьових профілів з персоналізованого прогнозування.
    observations = [
        item for item in observations
        if item.speaker.strip().casefold() not in {"невідомий спікер", "гість", "guest", "unknown speaker"}
    ]
    if args.data_mode == "real":
        observations = [item for item in observations if not item.is_synthetic]
    elif args.data_mode == "synthetic":
        observations = [item for item in observations if item.is_synthetic]

    predictions = predict_patterns(
        observations,
        window_minutes=args.window_minutes,
        min_opportunities=args.min_opportunities,
        min_distinct_dates=args.min_distinct_dates,
    )
    mode_names = {
        "real": "лише реальні",
        "synthetic": "лише синтетичні (контрольований тест)",
        "all": "реальні + синтетичні (тестовий режим)",
    }
    report = format_report(predictions, data_mode=mode_names[args.data_mode], window_minutes=args.window_minutes)
    print(report)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as output_file:
            output_file.write(report + "\n")
        print(f"\nЗвіт збережено: {args.output}")


if __name__ == "__main__":
    main()
