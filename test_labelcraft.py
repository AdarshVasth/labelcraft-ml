import contextlib
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from labelcraft import choose_batch, main, make_samples, run_trial


class LabelcraftTests(unittest.TestCase):
    def test_generator_is_repeatable_and_changes_with_seed(self):
        first_x, first_y = make_samples(100, 21)
        repeat_x, repeat_y = make_samples(100, 21)
        other_x, _ = make_samples(100, 22)
        np.testing.assert_array_equal(first_x, repeat_x)
        np.testing.assert_array_equal(first_y, repeat_y)
        self.assertFalse(np.array_equal(first_x, other_x))
        self.assertEqual(set(first_y), {0, 1})

    def test_uncertainty_picks_closest_available_examples(self):
        class Model:
            def predict_proba(self, features):
                return np.column_stack((1 - features[:, 0], features[:, 0]))

        features = np.array([[0.5], [0.99], [0.48], [0.45]])
        available = np.array([1, 2, 3])
        batch = choose_batch(Model(), features, available, 2, "uncertainty", None)
        np.testing.assert_array_equal(batch, [2, 3])

    def test_random_samples_without_replacement(self):
        available = np.array([3, 5, 7])
        batch = choose_batch(None, None, available, 3, "random", np.random.default_rng(1))
        self.assertCountEqual(batch, available)

    def test_strategies_share_baseline_and_respect_budget(self):
        trial = run_trial(seed=42, budget=17, batch_size=6)
        checkpoints = {"uncertainty": [], "random": []}
        for strategy, count, score in trial:
            self.assertTrue(0 <= score <= 1)
            checkpoints[strategy].append((count, score))
        for values in checkpoints.values():
            self.assertEqual([count for count, _ in values], [4, 10, 16, 17])
        self.assertEqual(checkpoints["uncertainty"][0], checkpoints["random"][0])
        self.assertEqual(trial, run_trial(seed=42, budget=17, batch_size=6))

    def test_minimum_budget_skips_acquisition(self):
        self.assertEqual([row[1] for row in run_trial(2, 4, 10)], [4, 4])

    def test_invalid_controls(self):
        for values in ((42, 3, 1), (42, 19, 0), (-1, 20, 1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                run_trial(*values)

    def test_cli_writes_trace_and_preserves_existing_file(self):
        with TemporaryDirectory() as directory:
            output = Path(directory, "trace.csv")
            args = ["--budget", "10", "--trials", "2", "--csv", str(output)]
            with contextlib.redirect_stdout(io.StringIO()) as display:
                main(args)
            self.assertIn("Gap (pp)", display.getvalue())
            with output.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 8)
            self.assertEqual({row["labels"] for row in rows}, {"4", "10"})
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            self.assertTrue(output.read_text().startswith("seed,strategy,labels"))


if __name__ == "__main__":
    unittest.main()
