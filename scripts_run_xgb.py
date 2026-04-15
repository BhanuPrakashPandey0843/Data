"""Execute IEEE-grade XGBoost research pipeline."""

from src.logging_config import setup_logging
from src.xgboost_research import XGBoostResearchConfig, run_xgboost_research


def main() -> None:
    setup_logging()
    run_xgboost_research(XGBoostResearchConfig())


if __name__ == "__main__":
    main()
