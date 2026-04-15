# Performance Comparison of Machine Learning Approaches for Groundwater Quality Assessment

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![ML Frameworks](https://img.shields.io/badge/Frameworks-Scikit--Learn%20%7C%20XGBoost%20%7C%20LightGBM-orange.svg)](https://github.com/microsoft/LightGBM)

## Overview
This repository contains a production-grade machine learning research pipeline for evaluating and comparing various predictive models in the context of groundwater quality assessment. Using hydrochemical data, the project classifies water quality into three distinct categories (Safe, Permissible, Unsafe) based on a computed Water Quality Index (WQI).

The study rigorously compares traditional statistical models (Logistic Regression) with state-of-the-art gradient boosting frameworks (XGBoost, LightGBM) and ensemble methods (Random Forest, SVM) to identify the most robust approach for environmental monitoring.

## Key Features
- **End-to-End Pipeline**: Automated data cleaning, WQI labeling, preprocessing, training, and evaluation.
- **Scientifically Derived Labels**: Labels are generated using BIS (Bureau of Indian Standards) thresholds and CPCB-inspired relative importance weights.
- **Multi-Model Benchmark**: Comprehensive comparison of Logistic Regression, Random Forest, SVM, XGBoost, and LightGBM.
- **Explainable AI (XAI)**: Integrated SHAP (SHapley Additive exPlanations) and permutation importance for model interpretability.
- **Spatial Analysis**: Evaluation of model performance with and without spatial features (Longitude/Latitude).
- **Temporal Validation**: Robust evaluation using temporal splits (Training: 2019-2022, Testing: 2023).

## Methodology

### 1. Water Quality Index (WQI) Computation
The project implements a weighted arithmetic index method. Parameters used include pH, TDS, NO3, F, Cl, SO4, and TH.
- **Standards**: Bureau of Indian Standards (BIS).
- **Weights**: Central Pollution Control Board (CPCB) inspired weights.
- **Classification**:
  - **Class 0 (Unsafe)**: WQI > 100
  - **Class 1 (Permissible)**: 50 ≤ WQI ≤ 100
  - **Class 2 (Safe)**: WQI < 50

### 2. Preprocessing Pipeline
- **Missing Value Imputation**: Median-based imputation for chemical parameters.
- **Scaling**: Robust scaling for feature normalization.
- **Feature Engineering**: Inclusion of spatial coordinates and derived hydrochemical ratios.
- **Robustness Testing**: Comparative study using two datasets (Dataset A with TDS, Dataset B without TDS) to evaluate model sensitivity.

## Project Structure
```text
.
├── configs/                # Logging and pipeline configurations
├── data/
│   ├── raw/                # Original CGWB datasets (CSV/PDF)
│   └── processed/          # Cleaned, labeled, and scaled Parquet files
├── src/                    # Core source code
│   ├── data_cleaning.py    # Robust data cleaning logic
│   ├── wqi.py              # WQI calculation and labeling
│   ├── preprocessing.py    # Scaling and train-test splitting
│   ├── modeling.py         # Model training orchestrator
│   └── evaluation.py       # Metrics and visualization logic
├── outputs/                # Model artifacts, metrics, and research reports
├── main.py                 # Pipeline entrypoint
└── requirements.txt        # Reproducible environment dependencies
```

## Model Comparison & Results

| Model | Test Accuracy | Test F1-Macro | Train-Test Gap | Top Features |
| :--- | :--- | :--- | :--- | :--- |
| **LightGBM** | **0.9351** | **0.9366** | 0.0549 | NO3, TH, F, EC |
| **XGBoost** | 0.9347 | 0.9362 | 0.0526 | NO3, TH, EC, F |
| **Random Forest** | 0.9136 | 0.9157 | 0.0718 | EC, TH, NO3, F |
| **Logistic Reg.** | 0.9303 | 0.9311 | 0.0083 | F, NO3, TH, Cl |

*Note: Results based on Dataset A. Full metrics available in `outputs/`.*

### Explainability
We use SHAP summary plots to visualize feature contributions. Hydrochemical parameters like **Nitrate (NO3)** and **Total Hardness (TH)** consistently emerge as the most significant predictors across all non-linear models.

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/groundwater-quality-ml.git
   cd groundwater-quality-ml
   ```

2. **Set up environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Usage

### Run the Full Pipeline
The pipeline executes data cleaning, labeling, preprocessing, training, and evaluation in sequence:
```bash
python main.py
```

### Run Specific Model Research
Individual scripts are provided for targeted model experimentation:
```bash
python scripts_run_lgbm.py
python scripts_run_rf.py
```

## Citation
If you use this research in your work, please cite:
```bibtex
@article{groundwater2024,
  title={Performance Comparison of Machine Learning Approaches for Groundwater Quality Assessment},
  author={Jasika et al.},
  journal={Machine Learning in Environmental Science},
  year={2024}
}
```

## License
Distributed under the MIT License. See `LICENSE` for more information.
