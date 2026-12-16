import unittest
from dataclasses import replace
from datetime import date
from math import log

from tennis_demo.history import Example, Features, Fixture, Result
from tennis_demo.model import EVEN, backtest, fit, predict, score
from tennis_demo.synthetic import season


class ModelTests(unittest.TestCase):
    def test_reversing_players_complements_the_probability(self):
        weights = (2.1, 1.3, -0.9)
        delta = Features(0.3, -0.1, 0.2)
        reverse = Features(*(-value for value in delta))
        self.assertAlmostEqual(predict(weights, delta) + predict(weights, reverse), 1)

    def test_learns_a_simple_signal(self):
        fixture = Fixture(date(2025, 1, 1), "A", "B", "hard")
        rows = [
            Example(fixture, Features(0.5, 0, 0), True),
            Example(fixture, Features(-0.5, 0, 0), False),
        ]
        weights = fit(rows)
        self.assertGreater(weights[0], 0)
        self.assertLess(score(weights, rows).log_loss, score(EVEN, rows).log_loss)

    def test_cutoff_freezes_weights_but_allows_later_history_updates(self):
        results = [
            Result(Fixture(date(2025, 1, day), "A", "B", "hard"), True, 90)
            for day in range(1, 5)
        ]
        cutoff = date(2025, 1, 3)
        original = backtest(results, cutoff)
        results[2] = replace(results[2], a_won=False)
        changed = backtest(results, cutoff)

        self.assertEqual(original.training_count, 2)
        self.assertEqual(original.holdout[0].fixture.day, cutoff)
        self.assertEqual(original.weights, changed.weights)
        self.assertEqual(original.holdout[0].features, changed.holdout[0].features)
        self.assertNotEqual(original.holdout[1].features, changed.holdout[1].features)

    def test_empty_split_is_rejected(self):
        for cutoff in [date(2025, 1, 1), date(2025, 5, 1)]:
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                backtest(season(), cutoff)

    def test_seeded_season_and_constant_baseline(self):
        results = list(season(42))
        self.assertEqual(results, list(season(42)))
        run = backtest(results, date(2025, 4, 1))
        self.assertEqual((run.training_count, len(run.holdout)), (540, 180))
        baseline = score(EVEN, run.holdout)
        self.assertAlmostEqual(baseline.log_loss, log(2))
        self.assertAlmostEqual(baseline.brier, 0.25)
