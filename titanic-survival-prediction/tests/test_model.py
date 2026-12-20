from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import load_artifact


def sample_input() -> pd.DataFrame:
    return pd.DataFrame([{
        "Age": 28, "SibSp": 0, "Parch": 0, "Fare": 35.0,
        "Pclass": 2, "Sex": "female", "Embarked": "S",
    }])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = load_artifact()

    def test_model_loads_and_predicts_valid_class(self):
        prediction = self.artifact["pipeline"].predict(sample_input())
        self.assertIn(int(prediction[0]), (0, 1))

    def test_probabilities_are_valid_and_sum_to_one(self):
        probabilities = self.artifact["pipeline"].predict_proba(sample_input())[0]
        self.assertEqual(len(probabilities), 2)
        self.assertTrue(all(0 <= value <= 1 for value in probabilities))
        self.assertAlmostEqual(float(sum(probabilities)), 1.0, places=8)

    def test_preprocessing_accepts_missing_values_and_unseen_category(self):
        row = sample_input()
        row.loc[0, "Age"] = float("nan")
        row.loc[0, "Embarked"] = "UNKNOWN"
        result = self.artifact["pipeline"].predict(row)
        self.assertIn(int(result[0]), (0, 1))

    def test_dataset_and_target_are_valid(self):
        data = pd.read_csv(ROOT / "data" / "train.csv")
        self.assertEqual(len(data), 891)
        self.assertIn("Survived", data.columns)
        self.assertEqual(set(data["Survived"].unique()), {0, 1})


if __name__ == "__main__":
    unittest.main()
