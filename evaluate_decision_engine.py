"""
Експериментальне оцінювання політики прийняття рішень системи «Домівка».

Порівняння простого порогового правила з розробленим алгоритмом
формування рекомендацій на хронологічно розділених навчальній
і тестовій вибірках.

Позитивним результатом вважається наявність відповідної команди,
а не підтвердження рекомендації користувачем.

Модуль не змінює базу даних та не керує фізичними пристроями.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from behavior_learning import Observation, load_observations
from behavior_prediction import (
    PRIOR_ALPHA, PRIOR_BETA, WEEKDAYS_UK, _beta_quantile,
    _circular_distance, _time_to_minutes,
)
from decision_engine import DecisionKind, DecisionPolicy, decide
from evaluate_domivko import TestRow, evaluate

DEFAULT_THRESHOLDS = (0.50, 0.65, 0.80, 0.90)
EXCLUDE_SPEAKERS = {"гість", "guest", "невідомий спікер", "unknown", "anonymous", "gui"}


@dataclass(frozen=True)
class PredictionContext:
    speaker: str
    room: str
    device: str
    action: str
    typical_time: str
    weekdays: list[str]
    probability: float
    credible_interval_95: tuple[float, float]
    successes: int
    opportunities: int
    real_observations: int
    synthetic_observations: int
    data_sufficiency: str


@dataclass(frozen=True)
class EvaluationRow:
    threshold: float
    speaker: str
    room: str
    device: str
    action: str
    typical_time: str
    weekdays: str
    date: str
    probability: float
    actual: int
    credible_low: float
    credible_high: float
    data_sufficiency: str
    raw_recommendation: int
    policy_recommendation: int
    decision_kind: str
    policy_reason: str
    train_successes: int
    train_opportunities: int
    real_observations: int
    synthetic_observations: int


def _pattern_key(row: TestRow) -> tuple[str, str, str, str, str, str]:
    return (row.speaker, row.room, row.device, row.action, row.typical_time, row.weekdays)


def _build_prediction_contexts(
    rows: list[TestRow], splits: dict, window_minutes: int,
    min_opportunities: int, min_distinct_dates: int,
) -> dict[tuple[str, str, str, str, str, str], PredictionContext]:
    """Формування контексту прогнозування виключно на основі навчальної вибірки."""
    by_speaker_action: dict[str, dict[tuple[str, str, str], list[Observation]]] = {}
    for speaker, (train, *_rest) in splits.items():
        grouped = defaultdict(list)
        for obs in train:
            grouped[(obs.room, obs.device, obs.action)].append(obs)
        by_speaker_action[speaker] = grouped

    contexts = {}
    for row in rows:
        key = _pattern_key(row)
        if key in contexts:
            continue
        weekday_names = [d.strip() for d in row.weekdays.split(",") if d.strip()]
        eligible_weekdays = {i for i, name in enumerate(WEEKDAYS_UK) if name in weekday_names}
        center = _time_to_minutes(row.typical_time)
        matched = [
            obs for obs in by_speaker_action[row.speaker][(row.room, row.device, row.action)]
            if obs.timestamp.weekday() in eligible_weekdays
            and _circular_distance(obs.timestamp.hour * 60 + obs.timestamp.minute, center) <= window_minutes
        ]
        # Кожна дата з відповідною дією враховується один раз незалежно від кількості команд.
        unique_positive_days = len({obs.timestamp.date() for obs in matched})
        if unique_positive_days != row.train_successes:
            raise RuntimeError(
                f"Не збіглися навчальні дні для {row.speaker}: "
                f"{unique_positive_days} != {row.train_successes}"
            )
        alpha = PRIOR_ALPHA + row.train_successes
        beta = PRIOR_BETA + row.train_opportunities - row.train_successes
        computed_mean = alpha / (alpha + beta)
        if not math.isclose(computed_mean, row.probability, abs_tol=1e-10):
            raise RuntimeError("Виявлено невідповідність прогнозу та апостеріорного розподілу")
        ci = (_beta_quantile(0.025, alpha, beta), _beta_quantile(0.975, alpha, beta))
        if row.train_opportunities < min_opportunities or unique_positive_days < min_distinct_dates:
            sufficiency = "недостатньо даних"
        elif row.train_opportunities >= 28 and unique_positive_days >= 10:
            sufficiency = "відносно достатньо для тесту"
        else:
            sufficiency = "попередня оцінка"
        contexts[key] = PredictionContext(
            speaker=row.speaker, room=row.room, device=row.device, action=row.action,
            typical_time=row.typical_time, weekdays=weekday_names,
            probability=row.probability, credible_interval_95=ci,
            successes=row.train_successes, opportunities=row.train_opportunities,
            real_observations=sum(not o.is_synthetic for o in matched),
            synthetic_observations=sum(o.is_synthetic for o in matched),
            data_sufficiency=sufficiency,
        )
    return contexts


def score_binary(rows: list[EvaluationRow], recommendation_field: str) -> dict[str, Any]:
    """Оцінювання відповідності сформованих рекомендацій зафіксованим діям."""
    n = len(rows)
    tp = fp = tn = fn = 0
    for item in rows:
        predicted = bool(getattr(item, recommendation_field))
        if predicted and item.actual:
            tp += 1
        elif predicted and not item.actual:
            fp += 1
        elif not predicted and item.actual:
            fn += 1
        else:
            tn += 1
    recommendations = tp + fp
    positives = tp + fn
    precision = tp / recommendations if recommendations else None
    recall = tp / positives if positives else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall > 0
          else None)
    # Охоплення — частка тестових можливостей, для яких сформовано рекомендацію.
    coverage = recommendations / n if n else None
    return {
        "opportunities": n,
        "positive_action_days": positives,
        "recommendations": recommendations,
        "coverage": coverage,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarms_per_100_opportunities": fp / n * 100 if n else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def evaluate_decisions(
    observations: list[Observation], *, thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    train_fraction: float = 0.8, window_minutes: int = 30,
    min_train_days: int = 14, min_test_days: int = 7,
    min_pattern_observations: int = 3, min_opportunities: int = 14,
    min_distinct_dates: int = 3, min_matched_observations: int = 3,
    max_credible_interval_width: float = 0.60,
    demo_mode: bool = True,
) -> tuple[list[EvaluationRow], dict, dict, dict, dict]:
    """
Оцінювання політики прийняття рішень без внесення змін до БД.

Для всіх порогових значень використовуються однакові
навчальна та тестова вибірки.
"""
    if not thresholds or any(not 0 <= threshold <= 1 for threshold in thresholds):
        raise ValueError("Пороги повинні бути в межах 0..1")
    if min_opportunities < 1 or min_distinct_dates < 1 or min_matched_observations < 1:
        raise ValueError("Мінімальні обсяги даних повинні бути додатними")
    if not 0 <= max_credible_interval_width <= 1:
        raise ValueError("Ширина інтервалу повинна бути в межах 0..1")
    if demo_mode and any(not obs.is_synthetic for obs in observations):
        raise ValueError("Демо-режим експерименту потребує лише синтетичних спостережень")
    if not demo_mode and any(obs.is_synthetic for obs in observations):
        raise ValueError("Реальний режим експерименту не допускає синтетичних спостережень")

    test_rows, splits, skipped, counts = evaluate(
        observations, train_fraction=train_fraction, window_minutes=window_minutes,
        min_train_days=min_train_days, min_test_days=min_test_days,
        min_pattern_observations=min_pattern_observations,
    )
    if not test_rows:
        return [], splits, skipped, counts, {}
    contexts = _build_prediction_contexts(
        test_rows, splits, window_minutes, min_opportunities, min_distinct_dates,
    )
    evaluated: list[EvaluationRow] = []
    # Рішення для кожного шаблону обчислюється один раз для всіх його тестових дат за поточного порога.
    for threshold in thresholds:
        policy = DecisionPolicy(
            suggest_probability=threshold,
            confirm_probability=max(0.80, threshold),
            min_real_observations=min_matched_observations,
            max_credible_interval_width=max_credible_interval_width,
            require_real_data=True,
        )
        decisions = {key: decide(ctx, policy, demo_mode=demo_mode) for key, ctx in contexts.items()}
        for row in test_rows:
            ctx = contexts[_pattern_key(row)]
            result = decisions[_pattern_key(row)]
            evaluated.append(EvaluationRow(
                threshold=threshold,
                speaker=row.speaker,
                room=row.room, device=row.device, action=row.action,
                typical_time=row.typical_time, weekdays=row.weekdays,
                date=row.date, probability=row.probability, actual=row.actual,
                credible_low=ctx.credible_interval_95[0],
                credible_high=ctx.credible_interval_95[1],
                data_sufficiency=ctx.data_sufficiency,
                raw_recommendation=int(row.probability >= threshold),
                policy_recommendation=int(result.actionable_recommendation),
                decision_kind=result.kind.value,
                policy_reason=result.title,
                train_successes=row.train_successes,
                train_opportunities=row.train_opportunities,
                real_observations=ctx.real_observations,
                synthetic_observations=ctx.synthetic_observations,
            ))
    return evaluated, splits, skipped, counts, contexts


def summarize(rows: list[EvaluationRow], thresholds: tuple[float, ...], *, by_speaker: bool = False) -> list[dict]:
    result = []
    speakers = sorted({row.speaker for row in rows}) if by_speaker else [None]
    for speaker in speakers:
        for threshold in thresholds:
            subset = [r for r in rows if r.threshold == threshold and (speaker is None or r.speaker == speaker)]
            if not subset:
                continue
            kinds = Counter(r.decision_kind for r in subset)
            for mode, field in (("threshold_only", "raw_recommendation"),
                                ("decision_engine", "policy_recommendation")):
                stats = score_binary(subset, field)
                result.append({
                    "speaker": speaker if speaker is not None else "ALL",
                    "threshold": threshold,
                    "mode": mode,
                    **stats,
                    "blocked_insufficient_data": kinds[DecisionKind.INSUFFICIENT_DATA.value] if mode == "decision_engine" else None,
                    "blocked_test_data_only": kinds[DecisionKind.TEST_DATA_ONLY.value] if mode == "decision_engine" else None,
                    "blocked_below_threshold": kinds[DecisionKind.NO_RECOMMENDATION.value] if mode == "decision_engine" else None,
                    "suggest_count": kinds[DecisionKind.SUGGEST.value] if mode == "decision_engine" else None,
                    "confirm_count": kinds[DecisionKind.CONFIRM.value] if mode == "decision_engine" else None,
                })
    return result


def _write_csv(path: Path, data: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(data)


def _fmt(number: float | None, *, percent: bool = False) -> str:
    if number is None:
        return "н/д"
    return f"{number * 100:.1f}%" if percent else f"{number:.3f}"


def make_charts(output_dir: Path, overall: list[dict[str, Any]]) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib не встановлено — PNG-графіки не сформовано"

    plt.rcParams["font.family"] = "DejaVu Sans"
    groups = {mode: sorted((r for r in overall if r["mode"] == mode), key=lambda r: r["threshold"])
              for mode in ("threshold_only", "decision_engine")}
    labels = {"threshold_only": "Лише поріг", "decision_engine": "Decision engine"}
    same_curves = all(
        (x["recommendations"], x["precision"], x["recall"]) ==
        (y["recommendations"], y["precision"], y["recall"])
        for x, y in zip(groups["threshold_only"], groups["decision_engine"])
    )
    if same_curves:
        labels["threshold_only"] = "Порогове правило = Decision engine"
    display_modes = ("threshold_only",) if same_curves else ("threshold_only", "decision_engine")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for mode in display_modes:
        data = groups[mode]
        points = [(r["recall"], r["precision"], r["threshold"])
                  for r in data if r["precision"] is not None and r["recall"] is not None]
        if not points:
            continue
        ax.plot([x[0] for x in points], [x[1] for x in points], marker="o", label=labels[mode])
        for recall, precision, threshold in points:
            ax.annotate(f"{threshold:.0%}", (recall, precision), xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Recall — частка виявлених дій", ylabel="Precision — частка підтверджених діями пропозицій",
           title="Precision–Recall для порогів рекомендацій", xlim=(0, 1.04), ylim=(0, 1.04))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "precision_recall.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for mode in display_modes:
        data = groups[mode]
        points = [(r["coverage"], r["precision"], r["threshold"])
                  for r in data if r["precision"] is not None and r["coverage"] is not None]
        if not points:
            continue
        ax.plot([x[0] for x in points], [x[1] for x in points], marker="o", label=labels[mode])
        for coverage, precision, threshold in points:
            ax.annotate(f"{threshold:.0%}", (coverage, precision), xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Охоплення тестових можливостей", ylabel="Precision",
           title="Компроміс між охопленням і точністю", xlim=(0, 1.04), ylim=(0, 1.04))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "coverage_precision.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for mode in display_modes:
        data = groups[mode]
        ax.plot([r["threshold"] * 100 for r in data],
                [r["recommendations"] for r in data], marker="o", label=labels[mode])
    ax.set(xlabel="Поріг рекомендації, %", ylabel="Кількість пропозицій у тестових можливостях",
           title="Як поріг впливає на кількість рекомендацій")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "recommendation_volume.png", dpi=180)
    plt.close(fig)
    return None


def _parse_thresholds(raw: str) -> tuple[float, ...]:
    try:
        values = tuple(sorted(set(float(x.strip()) for x in raw.split(","))))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Вкажіть пороги через кому, наприклад 0.5,0.65,0.8,0.9") from error
    if not values or not all(math.isfinite(x) and 0 <= x <= 1 for x in values):
        raise argparse.ArgumentTypeError("Пороги повинні бути скінченними числами в межах 0..1")
    return values


def run(args: argparse.Namespace) -> dict[str, Any]:
    db = Path(args.db).expanduser().resolve()
    if not db.is_file() or db.stat().st_size == 0:
        raise FileNotFoundError(f"БД відсутня або порожня: {db}")
    if args.min_matched_observations < 1 or args.min_opportunities < 1 or args.min_distinct_dates < 1:
        raise ValueError("Мінімальні вимоги до даних повинні бути додатними")
    out = Path(args.output_dir).expanduser().resolve()
    if out == db.parent:
        raise ValueError("Оберіть підпапку для результатів, а не кореневу папку БД")
    raw = load_observations(str(db), include_synthetic=True, include_failed=False)
    observations = [obs for obs in raw if obs.speaker.strip().casefold() not in EXCLUDE_SPEAKERS]
    observations = [obs for obs in observations if obs.is_synthetic == (args.data_mode == "synthetic")]
    if args.speaker:
        observations = [obs for obs in observations if obs.speaker == args.speaker]
    if not observations:
        raise ValueError("Для цього режиму / спікера немає придатних команд")
    assessed, splits, skipped, counts, contexts = evaluate_decisions(
        observations,
        thresholds=args.thresholds,
        train_fraction=args.train_fraction, window_minutes=args.window_minutes,
        min_train_days=args.min_train_days, min_test_days=args.min_test_days,
        min_pattern_observations=args.min_pattern_observations,
        min_opportunities=args.min_opportunities,
        min_distinct_dates=args.min_distinct_dates,
        min_matched_observations=args.min_matched_observations,
        max_credible_interval_width=args.max_credible_interval_width,
        demo_mode=(args.data_mode == "synthetic"),
    )
    if not assessed:
        raise ValueError(f"Немає тестових випадків із шаблонами; пропущені спікери: {skipped}")

    overall = summarize(assessed, args.thresholds)
    speakers = summarize(assessed, args.thresholds, by_speaker=True)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "threshold_comparison.csv", overall, list(overall[0]))
    _write_csv(out / "threshold_by_speaker.csv", speakers, list(speakers[0]))
    _write_csv(out / "test_decisions.csv", [asdict(x) for x in assessed],
               list(EvaluationRow.__dataclass_fields__))

    summary = {
        "database": str(db),
        "data_mode": args.data_mode,
        "demo_mode": args.data_mode == "synthetic",
        "train_fraction": args.train_fraction,
        "window_minutes": args.window_minutes,
        "thresholds": list(args.thresholds),
        "min_opportunities": args.min_opportunities,
        "min_distinct_dates": args.min_distinct_dates,
        "min_matched_observations": args.min_matched_observations,
        "max_credible_interval_width": args.max_credible_interval_width,
        "input_observations": len(observations),
        "evaluated_speakers": sorted(splits),
        "skipped_speakers": skipped,
        "training_patterns_by_speaker": counts,
        "unique_training_patterns": len(contexts),
        "test_opportunities_per_threshold": len(assessed) // len(args.thresholds),
        "policy_disagreements_with_raw_threshold": sum(
            r.policy_recommendation != r.raw_recommendation for r in assessed
        ),
        "overall": overall,
        "by_speaker": speakers,
        "warnings": [
            "Оцінювання на синтетичних подіях демонструє алгоритм, але не його якість у реальних домогосподарствах.",
            "Позитивний результат означає наявність відповідної команди, а не прийняття рекомендації користувачем.",
            "Кандидатні звички виявлені лише на навчальній історії; невиявлені сценарії не входять до оцінки.",
            "Відсутня команда вважалася відсутністю дії; не враховано присутність особи та поточний стан пристрою.",
            "Кандидати — шаблон × відповідний календарний день. Це не реальні повідомлення, показані користувачу.",
            "Підбір порога на цій тестовій вибірці є попереднім: для підтвердження оптимальності потрібна окрема валідаційна і фінальна тестова вибірки.",
            "Оцінювання політики використовує реальні функції DecisionPolicy/decide, але не взаємодіє з пристроями та не записує відгуки в БД.",
        ],
    }
    (out / "decision_evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    chart_warning = make_charts(out, overall)
    report = [
        "ОЦІНЮВАННЯ РЕКОМЕНДАЦІЙ DECISION ENGINE — «ДОМІВКА»",
        "=" * 58,
        f"Режим: {args.data_mode}; спостережень: {len(observations)}; спікерів: {len(splits)}",
        f"Шаблонів навчання: {len(contexts)}; тестових можливостей НА КОЖЕН поріг: {len(assessed) // len(args.thresholds)}",
        f"Хронологічний поділ: {args.train_fraction:.0%} навчальний період; "
        f"часове вікно ±{args.window_minutes} хв",
        f"Мінімум дат-можливостей: {args.min_opportunities}; мінімум дат із дією: {args.min_distinct_dates}; "
        f"мінімум спостережень: {args.min_matched_observations}",
        f"Макс. ширина 95% інтервалу: {args.max_credible_interval_width:.2f}",
        "",
        "Усі значення Precision оцінюють збіг пропозиції з ЗАРЕЄСТРОВАНОЮ ДІЄЮ, не суб'єктивну корисність.",
        "",
        "ПОРІВНЯННЯ ПОЛІТИК:",
    ]
    for row in overall:
        report.append(
            f"{row['threshold']:.0%} | {row['mode']:15} | рекомендацій {row['recommendations']:3} "
            f"({ _fmt(row['coverage'], percent=True):>6} охоплення) | "
            f"Precision {_fmt(row['precision'], percent=True):>6} | "
            f"Recall {_fmt(row['recall'], percent=True):>6} | "
            f"F1 {_fmt(row['f1']):>5} | FP {row['fp']:3}"
        )
    report.extend([
        "",
        f"Відмінностей між простим порогом та Decision engine: "
        f"{summary['policy_disagreements_with_raw_threshold']} із {len(assessed)} оцінювань.",
        "",
        "ПО СПІКЕРАХ (лише decision_engine):",
    ])
    for row in speakers:
        if row["mode"] != "decision_engine":
            continue
        report.append(
            f"{row['speaker']:12} {row['threshold']:.0%}: рекомендацій {row['recommendations']:3}; "
            f"Precision {_fmt(row['precision'], percent=True)}; Recall {_fmt(row['recall'], percent=True)}; "
            f"FP {row['fp']}"
        )
    report.extend(["", "МЕТОДОЛОГІЧНІ ОБМЕЖЕННЯ:", *["• " + msg for msg in summary["warnings"]]])
    if chart_warning:
        report.append("• " + chart_warning)
    (out / "decision_evaluation_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\nФайли результатів: {out}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Порівняльне оцінювання порогів формування рекомендацій системи «Домівка»")
    parser.add_argument("--db", default=str(Path(__file__).resolve().parent / "domivko.db"))
    parser.add_argument("--data-mode", choices=("synthetic", "real"), default="synthetic")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "decision_evaluation_results"))
    parser.add_argument("--speaker", help="Необов'язкове ім'я спікера для окремого оцінювання")
    parser.add_argument("--thresholds", type=_parse_thresholds, default=DEFAULT_THRESHOLDS,
                        help="Пороги через кому: 0.50,0.65,0.80,0.90")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--window-minutes", type=int, default=30)
    parser.add_argument("--min-train-days", type=int, default=14)
    parser.add_argument("--min-test-days", type=int, default=7)
    parser.add_argument("--min-pattern-observations", type=int, default=3)
    parser.add_argument("--min-opportunities", type=int, default=14)
    parser.add_argument("--min-distinct-dates", type=int, default=3)
    parser.add_argument("--min-matched-observations", type=int, default=3)
    parser.add_argument("--max-credible-interval-width", type=float, default=0.60)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
