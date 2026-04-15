"""Execute logistic regression research experiment."""

from src.logging_config import setup_logging
from src.logistic_regression_research import (
    LogisticRegressionResearchConfig,
    run_logistic_regression_research,
)


def main() -> None:
    setup_logging()
    run_logistic_regression_research(
        LogisticRegressionResearchConfig(
            train_path="data/processed/final_train.parquet",
            test_path="data/processed/final_test.parquet",
        )
    )


if __name__ == "__main__":
    main()
