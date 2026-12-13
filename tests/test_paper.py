from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from pbi_loss.config import load_config
from pbi_loss.sensitivity import choose_on_training_days
from pbi_loss.model import design, sun_factor
from pbi_loss.data import load_features
from pbi_loss.experiments import run_protocol
from pbi_loss.model import LossModel
from pbi_loss.protocols import make_folds

ROOT = Path(__file__).resolve().parents[1]


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config(ROOT/'configs/paper.json')
        cls.frame = load_features(ROOT/'data/reference/paper_features.csv.gz', cls.config['processing'])

    def test_manuscript_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            records = run_protocol(self.frame, self.config, directory, 'lodo')
        self.assertEqual(records[0]['n'], 11632)
        self.assertEqual(records[1]['n'], 9902)
        self.assertAlmostEqual(records[0]['MSE'], 0.015437771544797928, places=12)
        self.assertAlmostEqual(records[1]['MSE'], 0.00795149005211372, places=12)

    def test_outer_labels_do_not_influence_nested_choice(self):
        dates = self.frame.date.to_numpy()
        _, train, test = next(make_folds(self.frame, 'lodo'))
        y = self.frame.loss.to_numpy().copy()
        matrices = [design(self.frame.pbi, sun_factor(self.frame.hour_decimal), power)
                    for power in (0.7, 1.0)]
        a, scores = choose_on_training_days(matrices, y, dates, train, [0, 1])
        y[test] = 1 - y[test]
        b, updated = choose_on_training_days(matrices, y, dates, train, [0, 1])
        self.assertEqual(a, b)
        np.testing.assert_array_equal(scores, updated)

    def test_paired_fit_matches_every_saved_prediction(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('paired', ROOT/'evaluation/compare_mobilenet.py')
        paired = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(paired)
        test, model, diff = paired.refit(paired.REF/'paired_train.csv.gz',
                                         paired.REF/'paired_test_predictions.csv.gz')
        self.assertEqual(len(test), 2526)
        self.assertLess(diff, 1e-10)
        saved, _ = LossModel.load(ROOT/'models/paired_comparison.json')
        np.testing.assert_allclose(saved.coefficients, model.coefficients, rtol=0, atol=1e-10)

    def test_paired_evaluation(self):
        paired = pd.read_csv(ROOT/'data/reference/paired_test_predictions.csv.gz')
        self.assertTrue(paired.relpath.is_unique)
        days = pd.to_datetime(paired.datetime).dt.day.value_counts().to_dict()
        self.assertEqual(days, {13: 879, 15: 943, 22: 704})
        a = np.mean((paired.loss - paired.pbi_loss)**2)
        b = np.mean((paired.loss - paired.mobilenet_v1)**2)
        self.assertAlmostEqual(a, 0.011993121557842476, places=12)
        self.assertAlmostEqual(b, 0.014449245935510953, places=12)

    def test_test_labels_do_not_change_fit(self):
        _, train, test = next(make_folds(self.frame, 'random_days', 42))
        changed = self.frame.copy()
        changed.loc[test, 'loss'] = 1-changed.loc[test, 'loss']
        def fit(frame):
            selected = frame.iloc[train]
            return LossModel.fit(selected.pbi, selected.hour_decimal, selected.loss)
        np.testing.assert_array_equal(fit(self.frame).coefficients, fit(changed).coefficients)


if __name__ == '__main__':
    unittest.main()
