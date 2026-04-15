# Random Forest Research Report

## 1. Dataset Summary
- Train file: `data\processed\final_train.parquet`
- Test file: `data\processed\final_test.parquet`
- Features: pH, EC, CO3, HCO3, Cl, SO4, NO3, PO4, TH, Ca, Mg, Na, K, F, SiO2, Latitude, Longitude

## 2. Model Configuration
- Baseline params: {'n_estimators': 200, 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt', 'class_weight': 'balanced', 'random_state': 42, 'n_jobs': -1}
- Tuned best params: {'n_estimators': 300, 'min_samples_split': 5, 'min_samples_leaf': 3, 'max_features': 'log2', 'max_depth': 15, 'class_weight': 'balanced', 'random_state': 42, 'n_jobs': -1}
- class_weight: balanced
- CV folds: 5
- CV best f1_macro: 0.9356
- Final training time (s): 17.014

## 3. Class Distribution
- Class 0: 10524 (25.12%)
- Class 1: 17533 (41.85%)
- Class 2: 13838 (33.03%)

## 4. Performance
- Train accuracy/F1-macro: 0.9871 / 0.9875
- Test accuracy/F1-macro: 0.9136 / 0.9157
- Train precision/recall macro: 0.9873 / 0.9878
- Test precision/recall macro: 0.9178 / 0.9189

## 5. Overfitting Mitigation
- Train-test F1 gap=0.0718. Gap remains above target (<0.03), indicating residual overfitting.

## 6. ROC-AUC (One-vs-Rest)
- Train ROC-AUC (macro): 0.9997
- Test ROC-AUC (macro): 0.9904

## 7. Confidence Analysis
- Avg confidence (correct): 0.8936
- Avg confidence (incorrect): 0.6535
- High-confidence errors (p>0.80): 137

## 8. Gini Importance (RF)
- `EC`: 0.2400
- `TH`: 0.1459
- `NO3`: 0.1380
- `F`: 0.1133
- `Cl`: 0.1062
- `Na`: 0.0620
- `Mg`: 0.0570
- `SO4`: 0.0408
- `Ca`: 0.0289
- `HCO3`: 0.0233

## 9. Permutation Importance (RF on test set)
- `NO3`: mean=0.14866, std=0.00233
- `F`: mean=0.14523, std=0.00279
- `TH`: mean=0.09386, std=0.00168
- `EC`: mean=0.05961, std=0.00216
- `Cl`: mean=0.01082, std=0.00077
- `SO4`: mean=0.00758, std=0.00078
- `Mg`: mean=0.00582, std=0.00100
- `HCO3`: mean=0.00423, std=0.00047
- `Latitude`: mean=0.00201, std=0.00042
- `Ca`: mean=0.00164, std=0.00061

## 10. Feature Validation vs Logistic Regression
- Gini overlap count with LR top-10: 9
- Permutation overlap count with LR top-10: 8
- Permutation overlap features: Ca, Cl, EC, F, Mg, NO3, SO4, TH

## 11. Error Analysis
- Train Safe->Unsafe: 0, Unsafe->Safe: 1
- Test Safe->Unsafe: 0, Unsafe->Safe: 0
- Residual errors are likely concentrated near hydrochemical boundary cases.

## 12. Spatial Ablation
- With spatial accuracy: 0.9136
- Without spatial accuracy: 0.9090
- Difference (with - without): 0.0047

## 13. Feature Reduction Study (Top-10 permutation features)
- Test accuracy/F1-macro: 0.9153 / 0.9173
- Delta test F1 vs full model: 0.0016
- Features: NO3, F, TH, EC, Cl, SO4, Mg, HCO3, Latitude, Ca

## 14. Final Conclusion
- The refined Random Forest is scientifically stronger with train-only tuning, probabilistic diagnostics, and unbiased permutation-based importance.
- Outputs are reproducible and publication-ready for final comparative analysis.