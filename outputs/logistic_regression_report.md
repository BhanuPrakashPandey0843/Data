# Logistic Regression Research Report

## 1. Dataset Summary
- Train file: `data/processed/final_train.parquet`
- Test file: `data/processed/final_test.parquet`
- Train rows: 41895
- Features used: pH, EC, CO3, HCO3, Cl, SO4, NO3, PO4, TH, Ca, Mg, Na, K, F, SiO2, Latitude, Longitude

## 2. Model Configuration
- Algorithm: Multinomial Logistic Regression (`lbfgs`)
- max_iter used: 1000
- random_state: 42
- class_weight: balanced

## 3. Class Imbalance Handling
- Class 0 count/pct: 10524 / 25.12%
- Class 1 count/pct: 17533 / 41.85%
- Class 2 count/pct: 13838 / 33.03%

## 4. Training Performance
- Accuracy: 0.9379
- Precision (macro): 0.9373
- Recall (macro): 0.9419
- F1-score (macro): 0.9394

## 5. Test Performance
- Accuracy: 0.9303
- Precision (macro): 0.9293
- Recall (macro): 0.9382
- F1-score (macro): 0.9311

## 6. Confusion Matrix Insights
- Train and test confusion matrices are saved under `outputs/`.
- Off-diagonal transitions indicate boundary uncertainty between permissible and adjacent classes.

## 7. Feature Importance Interpretation
- Ranking is based on mean absolute coefficient across multinomial classes.
- Safe-vs-unsafe direction is summarized using `safe_minus_unsafe`.

- `F` | abs_mean_coef=8.0105 | safe_minus_unsafe=-21.3564 (leans unsafe)
- `NO3` | abs_mean_coef=6.5472 | safe_minus_unsafe=-17.2200 (leans unsafe)
- `TH` | abs_mean_coef=5.9802 | safe_minus_unsafe=-16.0946 (leans unsafe)
- `Cl` | abs_mean_coef=4.1526 | safe_minus_unsafe=-10.2265 (leans unsafe)
- `SO4` | abs_mean_coef=2.7160 | safe_minus_unsafe=-6.7930 (leans unsafe)
- `EC` | abs_mean_coef=2.4929 | safe_minus_unsafe=-7.3229 (leans unsafe)
- `Na` | abs_mean_coef=0.7300 | safe_minus_unsafe=-1.8783 (leans unsafe)
- `Mg` | abs_mean_coef=0.5723 | safe_minus_unsafe=-1.5814 (leans unsafe)

## 8. Error Analysis
- Train: Safe->Unsafe=2, Unsafe->Safe=0
- Test: Safe->Unsafe=44, Unsafe->Safe=0

## 9. Spatial Feature Impact
- Test accuracy with spatial features: 0.9303
- Test accuracy without spatial features: 0.9275
- Accuracy difference (with - without): 0.0028

## 10. Final Conclusion
- Logistic Regression provides a transparent and reproducible baseline for groundwater quality classification.
- Balanced class weighting addresses train imbalance and improves macro-averaged fairness across classes.
- The model is publication-ready as a baseline benchmark with full error and interpretability artifacts.