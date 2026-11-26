"""Legacy unified-dataset entry point, intentionally disabled.

Disease-specific source datasets cannot be combined safely: an outcome that
was not measured by a source is unknown, not a negative diagnosis. Prepare
separate CSV files using the exact feature and label schema documented by
RealModelTrainer instead.
"""


class RealDatasetLoader:
    """Reject the retired cross-disease dataset workflow explicitly."""

    def load_unified(self):
        raise RuntimeError(
            "Cross-disease dataset merging is disabled. A missing diagnosis is "
            "unknown, not a negative label. Prepare separate disease-specific "
            "datasets with validated feature columns instead."
        )

    def process_and_save(self):
        """Retain a clear error for callers of the retired save operation."""
        return self.load_unified()


if __name__ == "__main__":
    RealDatasetLoader().process_and_save()
