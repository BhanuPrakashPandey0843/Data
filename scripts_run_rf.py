"""Execute Random Forest research experiment."""

from src.logging_config import setup_logging
from src.random_forest_research import RandomForestResearchConfig, run_random_forest_research


def main() -> None:
    setup_logging()
    run_random_forest_research(RandomForestResearchConfig())


if __name__ == "__main__":
    main()
