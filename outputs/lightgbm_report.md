# LightGBM Research Report

## 1. Model Configuration
- Objective: `multiclass`
- Metric: `multi_logloss`
- Boosting type: `gbdt`
- Best tuned parameters: {'subsample': 0.8, 'reg_lambda': 1.0, 'reg_alpha': 0.0, 'num_leaves': 50, 'n_estimators': 700, 'min_child_samples': 40, 'max_depth': 15, 'learning_rate': 0.1, 'colsample_bytree': 0.7}
- Best CV F1-macro: 0.9537
- Early stopping rounds: 50
- Best iteration: 169

## 2. Dataset Summary
- Class 0: 10524 (25.12%)
- Class 1: 17533 (41.85%)
- Class 2: 13838 (33.03%)

## 3. Performance
- Train accuracy/F1-macro: 0.9913 / 0.9915
- Test accuracy/F1-macro: 0.9351 / 0.9366
- Train precision/recall macro: 0.9913 / 0.9916
- Test precision/recall macro: 0.9365 / 0.9401
- Training time (s): 4.822

## 4. Overfitting Discussion
- Train-test F1 gap: 0.0549
- Gap target: 0.0300
- Gap status: above_target
- Recommended next regularization actions: reduce_num_leaves, increase_min_child_samples, increase_reg_alpha_or_reg_lambda

## 5. ROC-AUC (OvR)
- Train ROC-AUC (macro): 0.9996
- Test ROC-AUC (macro): 0.9949

## 6. Confidence Analysis
- Avg confidence (correct): 0.9674
- Avg confidence (incorrect): 0.7540
- High-confidence errors (p>0.80): 439

## 7. SHAP Interpretation
- Top SHAP features:
- `NO3`: 1.25877
- `TH`: 1.20470
- `F`: 1.10490
- `EC`: 1.02620
- `Cl`: 0.41000
- `SO4`: 0.30566
- `Mg`: 0.12716
- `Ca`: 0.11769
- `Longitude`: 0.09354
- `HCO3`: 0.07499

## 8. Feature Consistency Across Models
- LGBM-XGB overlap count: 9
- LGBM-RF overlap count: 9
- LGBM-LR overlap count: 8

## 9. Spatial Impact
- With spatial accuracy/F1: 0.9351 / 0.9366
- Without spatial accuracy/F1: 0.9332 / 0.9347
- Spatial delta accuracy: 0.0019
- Spatial delta F1: 0.0019

## 10. Final Conclusion
- LightGBM offers strong nonlinear modeling with fast training and robust multiclass discrimination.
- Combined with SHAP and cross-model consistency checks, it is suitable for IEEE comparative reporting.