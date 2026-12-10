"""Діагностична перевірка виявлених поведінкових шаблонів без внесення змін до бази даних."""
from __future__ import annotations

import argparse
from collections import Counter
from behavior_learning import DEFAULT_DB_PATH, detect_patterns, load_observations


def main() -> None:
    parser = argparse.ArgumentParser(description="Перевірка якості виявлених шаблонів «Домівки».")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="Шлях до SQLite-БД.")
    parser.add_argument("--min-observations", type=int, default=3)
    parser.add_argument("--time-tolerance", type=int, default=45)
    args = parser.parse_args()

    all_observations = load_observations(args.db, include_synthetic=True)
    real = [x for x in all_observations if not x.is_synthetic]
    synthetic = [x for x in all_observations if x.is_synthetic]

    def get_patterns(observations):
        return detect_patterns(
            observations,
            min_observations=args.min_observations,
            time_tolerance_minutes=args.time_tolerance,
        )

    all_patterns = get_patterns(all_observations)
    real_patterns = get_patterns(real)
    synthetic_patterns = get_patterns(synthetic)

    print("АУДИТ ПОВЕДІНКОВИХ ШАБЛОНІВ — «ДОМІВКА»")
    print("=" * 43)
    print(f"Команд у вибірці: {len(all_observations)}")
    print(f"  Реальних: {len(real)}")
    print(f"  Синтетичних: {len(synthetic)}")
    print(f"Шаблонів у змішаному режимі: {len(all_patterns)}")
    print(f"Шаблонів лише на реальних даних: {len(real_patterns)}")
    print(f"Шаблонів лише на синтетичних даних: {len(synthetic_patterns)}")

    weak = [p for p in all_patterns if p.distinct_dates < 3]
    synthetic_only = [p for p in all_patterns if p.real_observations == 0 and p.synthetic_observations > 0]
    mixed = [p for p in all_patterns if p.real_observations > 0 and p.synthetic_observations > 0]
    print(f"Шаблонів із менше ніж 3 різними датами: {len(weak)}")
    print(f"  Лише синтетичні спостереження: {len(synthetic_only)}")
    print(f"  Змішані реальні + синтетичні: {len(mixed)}")

    per_speaker = Counter(x.speaker for x in all_observations)
    print("\nКількість команд за спікерами:")
    for speaker, count in sorted(per_speaker.items()):
        print(f"  {speaker}: {count}")

    if weak:
        print("\nШаблони, які не варто використовувати для прогнозування без додаткових даних:")
        for p in sorted(weak, key=lambda x: (x.distinct_dates, x.speaker, x.typical_time)):
            print(
                f"  {p.speaker} | {p.device} / {p.action} | {p.room} | "
                f"час {p.typical_time} | подій {p.observations} | дат {p.distinct_dates}"
            )
    print("\nВисновок: шаблони з синтетичних даних перевіряють логіку алгоритму, але не є підтвердженням реальних звичок.")
    print("Цей аудит лише читає БД і нічого в ній не змінює.")


if __name__ == "__main__":
    main()
