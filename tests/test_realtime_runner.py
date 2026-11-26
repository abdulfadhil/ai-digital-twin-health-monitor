"""CSV batch-processing validation tests."""
import os
import tempfile
import unittest

import pandas as pd

from config import ALL_FEATURES
from realtime_runner import run_batch


class BatchRunnerTests(unittest.TestCase):
    def test_missing_feature_columns_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "incomplete.csv")
            pd.DataFrame({"age": [42]}).to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, "missing required feature columns"):
                run_batch(source)

    def test_valid_csv_is_processed(self):
        with tempfile.TemporaryDirectory() as directory:
            source = os.path.join(directory, "patients.csv")
            output = os.path.join(directory, "results.csv")
            row = {feature: 1.0 for feature in ALL_FEATURES}
            row.update({"age": 42, "blood_pressure": 122, "bmi": 23.5, "name": "Sample"})
            pd.DataFrame([row]).to_csv(source, index=False)
            result = run_batch(source, output)
            self.assertEqual(len(result), 1)
            self.assertTrue(os.path.exists(output))


if __name__ == "__main__":
    unittest.main()
