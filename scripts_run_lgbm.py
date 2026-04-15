"""Execute publication-grade LightGBM pipeline."""

from src.lightgbm_research import LightGBMResearchConfig, run_lightgbm_research
from src.logging_config import setup_logging


def main() -> None:
    setup_logging()
    run_lightgbm_research(LightGBMResearchConfig())


if __name__ == "__main__":
    main()
