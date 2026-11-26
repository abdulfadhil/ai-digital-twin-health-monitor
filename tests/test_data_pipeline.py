"""Regression tests for safeguards around development and source data."""
import unittest

from data.real_dataset_loader import RealDatasetLoader


class DataPipelineTests(unittest.TestCase):
    def test_cross_disease_dataset_merge_is_disabled(self):
        with self.assertRaisesRegex(RuntimeError, "unknown, not a negative label"):
            RealDatasetLoader().load_unified()


if __name__ == "__main__":
    unittest.main()
