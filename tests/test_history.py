import unittest
from dataclasses import replace
from datetime import date

from tennis_demo.history import Features, Fixture, Result, examples


def match(day, a="A", b="B", surface="clay", won=True, minutes=60):
    return Result(Fixture(date(2025, 1, day), a, b, surface), won, minutes)


class HistoryTests(unittest.TestCase):
    def test_cold_start_is_neutral(self):
        self.assertEqual(next(examples([match(1)])).features, Features(0, 0, 0))

    def test_current_and_future_results_cannot_change_a_prediction(self):
        first, target, future = match(1), match(2), match(3)
        expected = list(examples([first, target]))[1].features
        changed = [
            replace(future, minutes=210, a_won=False),
            replace(target, minutes=180, a_won=False),
            first,
        ]
        self.assertEqual(list(examples(changed))[1].features, expected)

    def test_same_day_is_batched_even_for_a_repeat_player(self):
        rows = list(examples([match(1), match(1, b="C"), match(2, b="D")]))
        self.assertEqual(rows[1].features, Features(0, 0, 0))
        self.assertAlmostEqual(rows[2].features.form, 3 / 4 - 1 / 2)
        self.assertAlmostEqual(rows[2].features.workload, 120 / 600)

    def test_workload_includes_seven_days_ago_but_excludes_eight(self):
        rows = list(examples([
            match(1, minutes=90),
            match(2, minutes=150),
            match(9, b="C"),
        ]))
        self.assertAlmostEqual(rows[-1].features.workload, 150 / 600)

    def test_surface_history_is_separate_from_recent_form(self):
        rows = list(examples([match(1), match(2, surface="grass")]))
        self.assertAlmostEqual(rows[1].features.form, 2 / 3 - 1 / 3)
        self.assertEqual(rows[1].features.surface_form, 0)
        clay = list(examples([match(1), match(2)]))
        self.assertAlmostEqual(clay[1].features.surface_form, 3 / 5 - 2 / 5)

    def test_recent_form_drops_the_eleventh_most_recent_result(self):
        season = [match(1, won=False)] + [match(day) for day in range(2, 13)]
        last = list(examples(season))[-1]
        self.assertAlmostEqual(last.features.form, 11 / 12 - 1 / 12)

    def test_input_order_is_irrelevant(self):
        results = [match(1), match(2), match(2, b="C"), match(3)]
        self.assertEqual(list(examples(results)), list(examples(reversed(results))))
