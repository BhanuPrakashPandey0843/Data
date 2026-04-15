"""Execute publication-grade SVM pipeline."""

from src.logging_config import setup_logging
from src.svm_research import SVMResearchConfig, run_svm_research


def main() -> None:
    setup_logging()
    run_svm_research(SVMResearchConfig())


if __name__ == "__main__":
    main()
