"""Small deterministic tests for behavior_prediction.py (stdlib unittest)."""
from datetime import datetime, timedelta
import unittest

from behavior_learning import Observation
from behavior_prediction import (
    _beta_quantile,
    _regularized_incomplete_beta,
    predict_patterns,
)


class BayesianPredictionTests(unittest.TestCase):
    def test_uniform_beta_quantiles(self):
        self.assertAlmostEqual(_beta_quantile(0.025, 1, 1), 0.025, places=8)
        self.assertAlmostEqual(_beta_quantile(0.975, 1, 1), 0.975, places=8)

    def test_quantiles_invert_beta_cdf(self):
        for a, b in ((9, 3), (80, 7), (2, 10)):
            low = _beta_quantile(0.025, a, b)
            high = _beta_quantile(0.975, a, b)
            self.assertAlmostEqual(_regularized_incomplete_beta(low, a, b), 0.025, places=7)
            self.assertAlmostEqual(_regularized_incomplete_beta(high, a, b), 0.975, places=7)

    def test_beta_binomial_8_successes_of_10_opportunities(self):
        # Two calendar weeks: 10 weekdays. The target action occurs on 8 days.
        first_monday = datetime(2026, 1, 5, 7, 0)
        observations = []
        command_id = 1
        weekday_index = 0
        for day_offset in range(14):
            current = first_monday + timedelta(days=day_offset)
            if current.weekday() < 5:
                if weekday_index not in (3, 5):  # two missed weekday opportunities
                    observations.append(Observation(
                        command_id=command_id,
                        speaker="liliia",
                        room="Спальня",
                        device="Світло",
                        action="Увімкнення",
                        timestamp=current.replace(hour=7, minute=0),
                        is_synthetic=False,
                    ))
                    command_id += 1
                weekday_index += 1
            elif current.weekday() == 6:
                # Extend the observed calendar span through the second Sunday.
                observations.append(Observation(
                    command_id=command_id,
                    speaker="alex",
                    room="Вітальня",
                    device="Телевізор",
                    action="Увімкнення",
                    timestamp=current.replace(hour=18, minute=0),
                    is_synthetic=False,
                ))
                command_id += 1

        results = predict_patterns(observations, window_minutes=30, min_opportunities=10)
        target = next(
            p for p in results
            if p.speaker == "liliia" and p.device == "Світло" and p.action == "Увімкнення"
        )
        self.assertEqual(target.successes, 8)
        self.assertEqual(target.opportunities, 10)
        self.assertAlmostEqual(target.probability, 9 / 12, places=8)
        self.assertAlmostEqual(target.credible_interval_95[0], 0.482244, places=5)
        self.assertAlmostEqual(target.credible_interval_95[1], 0.939782, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
