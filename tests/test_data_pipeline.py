import unittest

from data.generate_real_format_data import gen_stroke
from data.real_dataset_loader import RealDatasetLoader


class DataPipelineTests(unittest.TestCase):

    def test_cross_disease_dataset_merge_is_disabled(self):
        loader = RealDatasetLoader()

        with self.assertRaisesRegex(
            RuntimeError,
            "Cross-disease dataset merging is disabled",
        ):
            loader.load_unified()

        with self.assertRaisesRegex(
            RuntimeError,
            "Cross-disease dataset merging is disabled",
        ):
            loader.process_and_save()

    def test_stroke_generator_has_approximately_five_percent_positive_labels(self):
        df = gen_stroke()

        self.assertEqual(len(df), 5000)
        self.assertIn("stroke", df.columns)

        positive_rate = df["stroke"].mean()

        self.assertGreaterEqual(positive_rate, 0.03)
        self.assertLessEqual(positive_rate, 0.07)

    def test_stroke_generator_is_reproducible(self):
        first = gen_stroke()
        second = gen_stroke()

        self.assertTrue(first.equals(second))

    def test_stroke_generator_rejects_invalid_row_counts(self):
        invalid_values = [0, -1, 1.5, True, False, "100"]

        for value in invalid_values:
            with self.subTest(n=value), self.assertRaises(ValueError):
                gen_stroke(n=value)


if __name__ == "__main__":
    unittest.main()
