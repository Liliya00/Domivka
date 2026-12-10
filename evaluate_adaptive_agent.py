"""Reproducible, READ-ONLY evaluation of Domivko's behavioral prediction.

Uses the actual behavior_learning and behavior_prediction functions. Evaluates
synthetic command history only; never imports Home Assistant or writes SQLite.

Run:
    python evaluate_adaptive_agent.py --db domivko.db --modules-dir . --out results_article

The 'policy' arm is a test-only reimplementation of the numerical thresholds
from decision_engine.DecisionPolicy (no real-data authorization gate). This
does NOT enable real-world recommendations from synthetic observations.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import statistics
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path


def load_module(name: str, modules_dir: Path):
    path = modules_dir / (name + ".py")
    if not path.exists():
        candidates = sorted(modules_dir.glob("[0-9][0-9]-" + name + ".py"))
        if not candidates:
            raise FileNotFoundError(f"Missing {name}.py in {modules_dir}")
        path = candidates[0]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def distance_minutes(a: int, b: int) -> int:
    diff = abs(a - b)
    return min(diff, 1440 - diff)


def minutes(text: str) -> int:
    hour, minute = map(int, text.split(":"))
    return hour * 60 + minute


def days_between(start: date, end: date):
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def pooled_probability(prediction, history, weekdays_uk):
    """Population-wide comparator ignoring individual user identity."""
    if not history:
        return 0.5
    center = minutes(prediction.typical_time)
    weekdays = {n for n, day in enumerate(weekdays_uk) if day in prediction.weekdays}
    first = min(o.timestamp.date() for o in history)
    last = max(o.timestamp.date() for o in history)
    users = {o.speaker for o in history}
    possible_dates = [d for d in days_between(first, last) if d.weekday() in weekdays]
    successes = {
        (o.speaker, o.timestamp.date()) for o in history
        if o.room == prediction.room and o.device == prediction.device
        and o.action == prediction.action and o.timestamp.weekday() in weekdays
        and distance_minutes(o.timestamp.hour * 60 + o.timestamp.minute, center) <= 30
    }
    return (1 + len(successes)) / (2 + len(users) * len(possible_dates))


def evaluate_one(predictions, history, future, first: date, last: date, weekdays_uk):
    index = {}
    for item in future:
        key = (item.speaker, item.room, item.device, item.action, item.timestamp.date())
        index.setdefault(key, []).append(item.timestamp.hour * 60 + item.timestamp.minute)

    week_map = {name: number for number, name in enumerate(weekdays_uk)}
    sets = {name: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "offered": 0,
                   "absolute_minute_errors": []} for name in
            ("always", "pooled_bayes", "bayes_050", "uncertainty_policy")}
    seen = set()
    rows = []
    for prediction in predictions:
        center = minutes(prediction.typical_time)
        days = {week_map[day] for day in prediction.weekdays if day in week_map}
        low, high = prediction.credible_interval_95
        # Mirror numerical DecisionPolicy thresholds for OFFLINE TESTING ONLY.
        # The production policy still blocks synthetic-only recommendations.
        policy_accepts = (
            prediction.probability >= 0.50
            and prediction.opportunities >= 14
            and prediction.successes >= 3
            and (high - low) <= 0.60
        )
        methods = {"always": True, "bayes_050": prediction.probability >= 0.50,
                   "uncertainty_policy": policy_accepts,
                   "pooled_bayes": pooled_probability(prediction, history, weekdays_uk) >= 0.50}
        for day in days_between(first, last):
            if day.weekday() not in days:
                continue
            key = (prediction.speaker, prediction.room, prediction.device,
                   prediction.action, day, center)
            if key in seen:
                continue
            seen.add(key)
            label_key = key[:4] + (day,)
            offsets = [distance_minutes(moment, center) for moment in index.get(label_key, [])]
            present = any(delta <= 30 for delta in offsets)
            for method, offered in methods.items():
                bucket = sets[method]
                if offered:
                    bucket["offered"] += 1
                if offered and present:
                    bucket["tp"] += 1
                    bucket["absolute_minute_errors"].append(min(offsets))
                elif offered and not present:
                    bucket["fp"] += 1
                elif not offered and present:
                    bucket["fn"] += 1
                else:
                    bucket["tn"] += 1
            rows.append({"speaker": prediction.speaker, "device": prediction.device,
                         "room": prediction.room, "action": prediction.action,
                         "day": day.isoformat(), "time": prediction.typical_time,
                         "observed": int(present), "posterior": round(prediction.probability, 5),
                         "recommend_bayes": int(methods["bayes_050"]),
                         "recommend_pooled": int(methods["pooled_bayes"]),
                         "recommend_policy": int(policy_accepts)})
    metrics = {}
    for method, bucket in sets.items():
        tp, fp, fn, tn = (bucket[k] for k in ("tp", "fp", "fn", "tn"))
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
        metrics[method] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                           "candidates": tp + fp + fn + tn,
                           "recommendations": bucket["offered"],
                           "precision": precision, "recall_candidate_windows": recall,
                           "f1_candidate_windows": f1,
                           "false_recommendation_fraction": fp / (tp + fp) if tp + fp else None,
                           "coverage": bucket["offered"] / (tp + fp + fn + tn) if tp + fp + fn + tn else None,
                           "mae_minutes_on_true_positives":
                               statistics.mean(bucket["absolute_minute_errors"]) if bucket["absolute_minute_errors"] else None}
    return metrics, rows


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_graphs(rows, out: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: CSV outputs created without figures")
        return
    sizes = sorted({r["train_events"] for r in rows})
    methods = [("always", "Baseline: always"), ("pooled_bayes", "Pooled Bayes"),
               ("bayes_050", "Personalized Bayes"),
               ("uncertainty_policy", "Decision policy")]
    for metric, title, filename in (
        ("false_recommendation_fraction", "False recommendations among issued proposals", "false_recommendations.png"),
        ("precision", "Precision on future days", "precision.png"),
        ("coverage", "Recommendation coverage", "coverage.png"),
    ):
        fig, ax = plt.subplots(figsize=(8.5, 5))
        for method, label in methods:
            relevant = sorted((r for r in rows if r["method"] == method), key=lambda r: r["train_events"])
            xs = [r["train_events"] for r in relevant if r[metric] is not None]
            ys = [r[metric] for r in relevant if r[metric] is not None]
            if xs:
                ax.plot(xs, ys, marker="o", linewidth=2, label=label)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Number of past synthetic interactions used for training")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / filename, dpi=160)
        plt.close(fig)


def bootstrap_day_intervals(full_windows, *, repetitions=2000, seed=2026):
    """Exploratory intervals: resample calendar days, never individual windows."""
    grouped = {}
    for row in full_windows:
        grouped.setdefault(row["day"], []).append(row)
    days = sorted(grouped)
    rng = random.Random(seed)

    def precision(rows, field=None):
        selected = rows if field is None else [r for r in rows if r[field] == 1]
        return sum(r["observed"] for r in selected) / len(selected) if selected else 0.0

    def f1(rows, field):
        tp = sum(r["observed"] == 1 and r[field] == 1 for r in rows)
        fp = sum(r["observed"] == 0 and r[field] == 1 for r in rows)
        fn = sum(r["observed"] == 1 and r[field] == 0 for r in rows)
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    precision_delta, f1_delta = [], []
    for _ in range(repetitions):
        sample = [row for day in rng.choices(days, k=len(days)) for row in grouped[day]]
        precision_delta.append(precision(sample, "recommend_bayes") - precision(sample))
        f1_delta.append(f1(sample, "recommend_bayes") - f1(sample, "recommend_pooled"))

    def percentile_interval(values):
        values.sort()
        return [values[int(0.025 * len(values))], values[int(0.975 * len(values))]]

    return {"resampling_unit": "day", "repetitions": repetitions, "seed": seed,
            "days": len(days), "precision_delta_personal_minus_always_95pct":
                percentile_interval(precision_delta),
            "f1_delta_personal_minus_pooled_95pct": percentile_interval(f1_delta)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--modules-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, default=Path("results_article"))
    parser.add_argument("--test-days", type=int, default=21)
    parser.add_argument("--gap-days", type=int, default=1)
    args = parser.parse_args()
    learner = load_module("behavior_learning", args.modules_dir)
    predictor = load_module("behavior_prediction", args.modules_dir)

    all_observations = learner.load_observations(str(args.db), include_synthetic=True)
    observations = [o for o in all_observations if o.is_synthetic and o.speaker.casefold() not in
                    {"гість", "guest", "unknown", "невідомий спікер"}]
    observations.sort(key=lambda item: (item.timestamp, item.command_id))
    if len(observations) < 100:
        raise SystemExit("Not enough synthetic events for chronological evaluation")
    last = observations[-1].timestamp.date()
    test_start = last - timedelta(days=args.test_days - 1)
    train_end = test_start - timedelta(days=args.gap_days + 1)
    future = [o for o in observations if o.timestamp.date() >= test_start]
    past = [o for o in observations if o.timestamp.date() <= train_end]
    if len(past) < 80 or not future:
        raise SystemExit("Insufficient past or test data")
    history_days = sorted({o.timestamp.date() for o in past})
    report_rows, all_windows = [], []
    last_full_windows = []
    for frac in (0.20, 0.40, 0.60, 0.80, 1.00):
        cut = history_days[max(0, math.ceil(len(history_days) * frac) - 1)]
        train = [o for o in past if o.timestamp.date() <= cut]
        predictions = predictor.predict_patterns(train)
        metrics, windows = evaluate_one(predictions, train, future, test_start, last, learner.WEEKDAYS_UK)
        if frac == 1.00:
            last_full_windows = windows
        for row in windows:
            all_windows.append({"train_events": len(train), **row})
        for method, metric in metrics.items():
            report_rows.append({"method": method, "train_fraction": frac,
                                "train_events": len(train), "train_end": cut.isoformat(),
                                "test_start": test_start.isoformat(), "test_end": last.isoformat(),
                                "patterns_predicted": len(predictions), **metric})
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "learning_curve_metrics.csv", report_rows)
    write_csv(args.out / "test_windows.csv", all_windows)
    save_graphs(report_rows, args.out)
    bootstrap = bootstrap_day_intervals(last_full_windows)
    (args.out / "bootstrap_intervals.json").write_text(
        json.dumps(bootstrap, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "experiment": "offline chronological synthetic-only prediction (no physical actuation)",
        "source_db": args.db.name, "all_eligible_observations": len(all_observations),
        "synthetic_observations": len(observations), "real_observations_excluded":
            sum(not o.is_synthetic for o in all_observations),
        "past_events_full": len(past), "heldout_events": len(future),
        "train_end_max": train_end.isoformat(), "test_start": test_start.isoformat(),
        "test_end": last.isoformat(), "test_days": args.test_days,
        "gap_days": args.gap_days,
        "important_limitations": [
            "Held-out events are synthetic, not evidence of deployed predictive accuracy.",
            "Only discovered candidate pattern/windows are scored; this is not whole-home recall.",
            "Every train size shares the same held-out period but may have different candidate windows.",
            "Decision-policy arm mirrors thresholds in test-only mode; production synthetic-data guard remains enabled.",
            "Higher precision may result from declining to recommend: report coverage alongside precision.",
        ],
    }
    (args.out / "experimental_protocol.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nFULL-HISTORY RESULTS:")
    for row in report_rows[-4:]:
        print(row)


if __name__ == "__main__":
    main()
