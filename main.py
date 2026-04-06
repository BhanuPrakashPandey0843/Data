"""Main entrypoint for groundwater quality ML research pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

from src.data_cleaning import DataCleaningConfig, run_data_cleaning
from src.evaluation import EvaluationConfig, run_evaluation
from src.logging_config import setup_logging
from src.modeling import ModelingConfig, run_model_training
from src.preprocessing import PreprocessingConfig, run_preprocessing
from src.wqi import WQIConfig, run_wqi_labeling


def run_pipeline() -> None:
    """Run the end-to-end pipeline in scientifically correct order."""
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("Starting groundwater quality pipeline.")

    cleaned_train_path = Path("data/processed/cleaned_2019_2022.parquet")
    cleaned_test_path = Path("data/processed/cleaned_2023.parquet")
    cleaned_path = run_data_cleaning(
        DataCleaningConfig(
            input_dir=Path("data/raw"),
            output_path=cleaned_train_path,
            test_output_path=cleaned_test_path,
            profile_output_path=Path("data/processed/cleaning_profile.json"),
        )
    )
    logger.info("Data cleaning completed: %s", cleaned_path)

    labeled_train_path = Path("data/processed/labeled_2019_2022_with_wqi.parquet")
    labeled_test_path = Path("data/processed/labeled_2023_with_wqi.parquet")
    labeled_path = run_wqi_labeling(
        WQIConfig(
            input_path=cleaned_path,
            output_path=labeled_train_path,
            test_input_path=cleaned_test_path,
            test_output_path=labeled_test_path,
        )
    )
    logger.info("WQI labeling completed: %s", labeled_path)

    dataset_a_path, dataset_b_path = run_preprocessing(
        PreprocessingConfig(
            input_path=labeled_path,
            test_input_path=labeled_test_path,
            output_dir=Path("data/processed"),
        )
    )
    logger.info("Preprocessing completed. Dataset A: %s", dataset_a_path)
    logger.info("Preprocessing completed. Dataset B: %s", dataset_b_path)

    model_dir = run_model_training(
        ModelingConfig(
            input_dir=Path("data/processed"),
            output_dir=Path("outputs/models"),
        )
    )
    logger.info("Model training completed: %s", model_dir)

    evaluation_dir = run_evaluation(
        EvaluationConfig(
            model_dir=model_dir,
            test_data_dir=Path("data/processed"),
            output_dir=Path("outputs/evaluation"),
        )
    )
    logger.info("Evaluation completed: %s", evaluation_dir)
    logger.info("Pipeline execution finished.")


if __name__ == "__main__":
    run_pipeline()

