"""
Хронологічне оцінювання поведінкового прогнозування системи «Домівка».

Поведінкові шаблони формуються виключно на навчальній вибірці,
а прогнозовані ймовірності оцінюються на тестовій вибірці.

Модуль не вносить змін до бази даних.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from behavior_learning import Observation, detect_patterns, load_observations
from behavior_prediction import PRIOR_ALPHA, PRIOR_BETA, WEEKDAYS_UK, _circular_distance, _time_to_minutes


@dataclass(frozen=True)
class TestRow:
    speaker: str
    room: str
    device: str
    action: str
    typical_time: str
    weekdays: str
    date: str
    probability: float
    actual: int
    baseline_probability: float
    train_successes: int
    train_opportunities: int
    train_first: str
    train_last: str


def dates_between(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def split_by_speaker(observations: list[Observation], train_fraction: float, min_train_days: int, min_test_days: int):
    """Хронологічний поділ спостережень кожного мовця на навчальну та тестову вибірки за календарними днями."""
    by_speaker = defaultdict(list)
    for obs in observations:
        by_speaker[obs.speaker].append(obs)
    splits = {}
    skipped = {}
    for speaker, rows in sorted(by_speaker.items()):
        rows.sort(key=lambda x: (x.timestamp, x.command_id))
        first, last = rows[0].timestamp.date(), rows[-1].timestamp.date()
        n_days = (last - first).days + 1
        train_days = int(n_days * train_fraction)
        if train_days < min_train_days or n_days - train_days < min_test_days:
            skipped[speaker] = f"Недостатня тривалість: {n_days} календарних днів"
            continue
        cutoff = first + timedelta(days=train_days)
        train = [x for x in rows if x.timestamp.date() < cutoff]
        test = [x for x in rows if x.timestamp.date() >= cutoff]
        if not train or not test:
            skipped[speaker] = "Немає команд в одній із частин вибірки"
            continue
        splits[speaker] = (train, test, first, cutoff, last)
    return splits, skipped


def evaluate(observations: list[Observation], *, train_fraction: float = 0.8,
             window_minutes: int = 30, min_train_days: int = 14,
             min_test_days: int = 7, min_pattern_observations: int = 3):
    if not 0.5 <= train_fraction <= 0.9:
        raise ValueError("train_fraction має бути в межах 0.5–0.9")
    if not 1 <= window_minutes <= 180:
        raise ValueError("window_minutes має бути в межах 1–180")
    if min_train_days < 1 or min_test_days < 1 or min_pattern_observations < 1:
        raise ValueError("Мінімальні кількості мають бути додатними")
    splits, skipped = split_by_speaker(observations, train_fraction, min_train_days, min_test_days)
    results: list[TestRow] = []
    patterns_count = {}
    for speaker, (train, test, first, cutoff, last) in splits.items():
        patterns = detect_patterns(train, min_observations=min_pattern_observations)
        patterns_count[speaker] = len(patterns)
        for pattern in patterns:
            center = _time_to_minutes(pattern.typical_time)
            weekday_set = {i for i, day in enumerate(WEEKDAYS_UK) if day in pattern.weekdays}
            if not weekday_set:
                continue
            def matching_days(items):
                return {obs.timestamp.date() for obs in items
                        if obs.room == pattern.room and obs.device == pattern.device
                        and obs.action == pattern.action and obs.timestamp.weekday() in weekday_set
                        and _circular_distance(obs.timestamp.hour * 60 + obs.timestamp.minute, center) <= window_minutes}
            train_eligible = [d for d in dates_between(first, cutoff - timedelta(days=1)) if d.weekday() in weekday_set]
            train_success_dates = matching_days(train)
            train_successes = sum(d in train_success_dates for d in train_eligible)
            train_opportunities = len(train_eligible)
            if not train_opportunities:
                continue
            # Апостеріорна оцінка ймовірності на основі навчальної вибірки.
            p = (PRIOR_ALPHA + train_successes) / (PRIOR_ALPHA + PRIOR_BETA + train_opportunities)
            # Базова оцінка за частотою днів із будь-якою командою мовця.
            # Обчислюється лише за навчальною вибіркою та використовується як орієнтир для порівняння.
            active_train_dates = {x.timestamp.date() for x in train}
            baseline = (1 + len(active_train_dates)) / (2 + (cutoff - first).days)
            test_success_dates = matching_days(test)
            for d in dates_between(cutoff, last):
                if d.weekday() not in weekday_set:
                    continue
                results.append(TestRow(
                    speaker=speaker, room=pattern.room, device=pattern.device,
                    action=pattern.action, typical_time=pattern.typical_time,
                    weekdays=", ".join(pattern.weekdays), date=d.isoformat(),
                    probability=p, actual=int(d in test_success_dates),
                    baseline_probability=baseline, train_successes=train_successes,
                    train_opportunities=train_opportunities, train_first=first.isoformat(),
                    train_last=(cutoff - timedelta(days=1)).isoformat(),
                ))
    return results, splits, skipped, patterns_count


def metrics(rows: list[TestRow]) -> dict[str, Any]:
    if not rows:
        return {"samples": 0, "positives": 0, "brier": None, "log_loss": None,
                "baseline_brier": None, "baseline_log_loss": None, "accuracy_at_0_5": None,
                "precision_at_0_5": None, "recall_at_0_5": None, "f1_at_0_5": None}
    n = len(rows)
    eps = 1e-12
    def logloss(p, y):
        p = min(1 - eps, max(eps, p))
        return -(y * math.log(p) + (1 - y) * math.log1p(-p))
    tp = sum(x.actual == 1 and x.probability >= 0.5 for x in rows)
    fp = sum(x.actual == 0 and x.probability >= 0.5 for x in rows)
    fn = sum(x.actual == 1 and x.probability < 0.5 for x in rows)
    tn = n - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {
        "samples": n, "positives": sum(x.actual for x in rows),
        "brier": sum((x.probability - x.actual)**2 for x in rows) / n,
        "log_loss": sum(logloss(x.probability, x.actual) for x in rows) / n,
        "baseline_brier": sum((x.baseline_probability - x.actual)**2 for x in rows) / n,
        "baseline_log_loss": sum(logloss(x.baseline_probability, x.actual) for x in rows) / n,
        "accuracy_at_0_5": (tp + tn) / n,
        "precision_at_0_5": precision, "recall_at_0_5": recall, "f1_at_0_5": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def save_csv(path: Path, records: list[dict], columns: list[str]):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def make_charts(output_dir: Path, summary: list[dict], rows: list[TestRow]):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib не встановлено; PNG-графіки пропущено"
    if summary:
        names = [r["speaker"] for r in summary if r["brier"] is not None]
        if names:
            values = [r["brier"] for r in summary if r["brier"] is not None]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(names, values)
            ax.set_ylabel("Brier score (менше — краще)")
            ax.set_xlabel("Спікер")
            ax.set_title("Якість прогнозування за спікерами")
            fig.tight_layout()
            fig.savefig(output_dir / "brier_by_speaker.png", dpi=180)
            plt.close(fig)
    if rows:
        # Калібрування прогнозів за п'ятьма інтервалами ймовірності.
        # На графіку відображаються лише інтервали зі спостереженнями.
        buckets = defaultdict(list)
        for x in rows:
            buckets[min(4, int(x.probability * 5))].append(x)
        predicted = [sum(x.probability for x in buckets[k])/len(buckets[k]) for k in sorted(buckets)]
        observed = [sum(x.actual for x in buckets[k])/len(buckets[k]) for k in sorted(buckets)]
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], linestyle="--", label="Ідеальна калібровка")
        ax.plot(predicted, observed, marker="o", label="Оцінка на тестових днях")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Прогнозована ймовірність", ylabel="Частка фактичних дій", title="Калібрування прогнозів")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "calibration.png", dpi=180)
        plt.close(fig)
    return None


def run(args):
    db = Path(args.db).expanduser().resolve()
    if not db.is_file() or db.stat().st_size == 0:
        raise FileNotFoundError(f"Робочу БД не знайдено або вона порожня: {db}")
    out = Path(args.output_dir).expanduser().resolve()
    if out == db.parent:
        raise ValueError("Оберіть окрему папку для результатів")
    raw = load_observations(str(db), include_synthetic=True, include_failed=False)
    excluded = {"гість", "guest", "невідомий спікер", "unknown", "anonymous", "gui"}
    raw = [x for x in raw if x.speaker.strip().lower() not in excluded]
    if args.data_mode == "synthetic":
        observations = [x for x in raw if x.is_synthetic]
    elif args.data_mode == "real":
        observations = [x for x in raw if not x.is_synthetic]
    else:
        observations = raw
    if args.speaker:
        observations = [x for x in observations if x.speaker == args.speaker]
    if not observations:
        raise ValueError("Немає придатних спостережень для вибраного режиму")
    rows, splits, skipped, counts = evaluate(
        observations, train_fraction=args.train_fraction, window_minutes=args.window_minutes,
        min_train_days=args.min_train_days, min_test_days=args.min_test_days,
        min_pattern_observations=args.min_pattern_observations,
    )
    out.mkdir(parents=True, exist_ok=True)
    from dataclasses import asdict
    save_csv(out / "test_predictions.csv", [asdict(x) for x in rows], list(TestRow.__dataclass_fields__))
    by_speaker = defaultdict(list)
    for row in rows:
        by_speaker[row.speaker].append(row)
    summary = []
    for speaker in sorted(set(splits) | set(skipped)):
        values = metrics(by_speaker[speaker])
        summary.append({"speaker": speaker, "patterns": counts.get(speaker, 0),
                        "skipped_reason": skipped.get(speaker, ""), **values})
    columns = ["speaker", "patterns", "skipped_reason", *metrics([]).keys(), "tp", "fp", "fn", "tn"]
    save_csv(out / "metrics_by_speaker.csv", summary, columns)
    overall = metrics(rows)
    details = {
        "database": str(db), "data_mode": args.data_mode,
        "train_fraction": args.train_fraction, "window_minutes": args.window_minutes,
        "total_observations": len(observations), "speaker_count": len(set(x.speaker for x in observations)),
        "evaluated_speakers": sorted(splits), "skipped_speakers": skipped,
        "discovered_training_patterns": counts,
        "total_test_predictions": len(rows), "overall": overall,
        "warnings": [
            "Синтетичні дані перевіряють програмну логіку, але не доводять якість на реальних користувачах.",
            "Відсутність команди прийнята за відсутність дії; присутність людини та стан пристрою невідомі.",
            "Шаблони відбираються тільки за навчальними даними. Оцінка стосується лише знайдених шаблонів, не всіх можливих дій.",
            "Календарні можливості за днями тижня та типові часові вікна — спрощення поточної моделі.",
            "Порівняльний baseline — частка днів з будь-якою командою спікера, а не оптимальний конкурент для кожної дії.",
        ],
    }
    (out / "evaluation_summary.json").write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
    chart_warning = make_charts(out, summary, rows)
    report = ["ОЦІНЮВАННЯ ПОВЕДІНКОВОГО ПРОГНОЗУВАННЯ «ДОМІВКА»", "=" * 58,
              f"Режим: {args.data_mode}", f"Спостережень: {len(observations)}",
              f"Спікерів оцінено: {len(splits)}", f"Тестових можливостей: {len(rows)}",
              f"Brier score: {overall['brier']}", f"Log loss: {overall['log_loss']}",
              f"Baseline Brier: {overall['baseline_brier']}",
              "", "ПО СПІКЕРАХ:"]
    for item in summary:
        report.append(f"{item['speaker']}: шаблонів {item['patterns']}; тестів {item['samples']}; Brier {item['brier']}; F1 {item['f1_at_0_5']}; {item['skipped_reason']}")
    report.extend(["", "ОБМЕЖЕННЯ:", *details["warnings"]])
    if chart_warning:
        report.append(chart_warning)
    (out / "evaluation_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nРезультати: {out}")
    return details


def main():
    parser = argparse.ArgumentParser(description="Хронологічне тестування персоналізованих прогнозів Домівки (тільки читання БД)")
    parser.add_argument("--db", default="domivko.db")
    parser.add_argument("--data-mode", choices=("synthetic", "real", "all"), default="synthetic")
    parser.add_argument("--speaker")
    parser.add_argument("--output-dir", default="evaluation_results")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--window-minutes", type=int, default=30)
    parser.add_argument("--min-train-days", type=int, default=14)
    parser.add_argument("--min-test-days", type=int, default=7)
    parser.add_argument("--min-pattern-observations", type=int, default=3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
