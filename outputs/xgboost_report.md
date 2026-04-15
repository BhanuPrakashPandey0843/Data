# XGBoost Research Report

## 1. Model Configuration
- Objective: `multi:softprob`
- Eval metric: `mlogloss`
- Tree method: `hist`
- Tuned parameters: {'subsample': 0.8, 'reg_lambda': 1.0, 'reg_alpha': 0.1, 'n_estimators': 700, 'max_depth': 6, 'learning_rate': 0.1, 'gamma': 0.1, 'colsample_bytree': 1.0}
- Best CV F1-macro: 0.9536
- Early stopping rounds: 50
- Best iteration: 271

## 2. Dataset and Imbalance
- Class 0: 10524 (25.12%)
- Class 1: 17533 (41.85%)
- Class 2: 13838 (33.03%)
- Imbalance handling via sample weighting: True

## 3. Final Performance
- Train accuracy/F1-macro: 0.9884 / 0.9888
- Test accuracy/F1-macro: 0.9347 / 0.9362
- Train precision/recall macro: 0.9884 / 0.9892
- Test precision/recall macro: 0.9357 / 0.9402
- Training time (s): 6.939

## 4. Overfitting Analysis
- Train-test F1 gap: 0.0526
- Target (<0.03) is ideal; higher values indicate residual overfitting requiring stronger regularization-depth trade-offs.

## 5. ROC-AUC (OvR)
- Train ROC-AUC (macro): 0.9995
- Test ROC-AUC (macro): 0.9949

## 6. Confidence Analysis
- Avg confidence (correct): 0.9671
- Avg confidence (incorrect): 0.7517
- High-confidence errors (p>0.80): 420

## 7. SHAP Interpretation
- Top SHAP drivers:
- `NO3`: 1.34304
- `TH`: 1.33386
- `EC`: 1.26546
- `F`: 1.24920
- `Cl`: 0.49388
- `SO4`: 0.41179
- `Ca`: 0.17407
- `Mg`: 0.16024
- `Longitude`: 0.15345
- `Latitude`: 0.13633

## 8. Cross-Model Feature Consistency
- XGB vs RF permutation overlap count: 9
- XGB vs LR overlap count: 8
- XGB-RF overlap features: Ca, Cl, EC, F, Latitude, Mg, NO3, SO4, TH
- XGB-LR overlap features: Ca, Cl, EC, F, Mg, NO3, SO4, TH

## 9. Error and Spatial Analysis
- Test Safe->Unsafe: 0
- Test Unsafe->Safe: 0
- Spatial with/without accuracy: 0.9347 / 0.9334
- Spatial accuracy difference: 0.0013

## 10. Final Conclusion
- The tuned XGBoost model provides strong nonlinear predictive capacity with robust probabilistic discrimination and transparent SHAP-based interpretation.
- Combined with temporal split discipline and leakage-safe training, this model is suitable as the final high-priority benchmark in comparative IEEE analysis.