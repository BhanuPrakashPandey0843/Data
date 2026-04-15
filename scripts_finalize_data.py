"""Run final correction tasks for ML-ready Dataset B."""

from src.final_data_prep import FinalDataPrepConfig, run_final_data_preparation
from src.logging_config import setup_logging


def main() -> None:
    setup_logging()
    run_final_data_preparation(
        FinalDataPrepConfig(
            outlier_strategy="clip",
        )
    )


if __name__ == "__main__":
    main()
