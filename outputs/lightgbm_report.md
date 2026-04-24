# LightGBM Research Report

## 1. Model Configuration
- Objective: `multiclass`
- Metric: `multi_logloss`
- Boosting type: `gbdt`
- Best tuned parameters: {'subsample': 0.7, 'reg_lambda': 5.0, 'reg_alpha': 0.0, 'num_leaves': 70, 'n_estimators': 300, 'min_child_samples': 40, 'max_depth': 10, 'learning_rate': 0.1, 'colsample_bytree': 0.8}
- Best CV F1-macro: 0.9539
- Early stopping rounds: 50
- Best iteration: 176

## 2. Dataset Summary
- Class 0: 10524 (25.12%)
- Class 1: 17533 (41.85%)
- Class 2: 13838 (33.03%)

## 3. Performance
- Train accuracy/F1-macro: 0.9907 / 0.9909
- Test accuracy/F1-macro: 0.9356 / 0.9371
- Train precision/recall macro: 0.9907 / 0.9911
- Test precision/recall macro: 0.9370 / 0.9407
- Training time (s): 4.510

## 4. Overfitting Discussion
- Train-test F1 gap: 0.0537
- Gap target: 0.0300
- Gap status: above_target
- Recommended next regularization actions: reduce_num_leaves, increase_min_child_samples, increase_reg_alpha_or_reg_lambda

## 5. ROC-AUC (OvR)
- Train ROC-AUC (macro): 0.9995
- Test ROC-AUC (macro): 0.9950

## 6. Confidence Analysis
- Avg confidence (correct): 0.9683
- Avg confidence (incorrect): 0.7597
- High-confidence errors (p>0.80): 438

## 7. SHAP Interpretation
- Top SHAP features:
- `TH`: 1.17751
- `NO3`: 1.15913
- `EC`: 1.05612
- `F`: 1.03107
- `Cl`: 0.40452
- `SO4`: 0.27800
- `Mg`: 0.11782
- `Ca`: 0.11290
- `Longitude`: 0.09110
- `Na`: 0.07673

## 8. Feature Consistency Across Models
- LGBM-XGB overlap count: 9
- LGBM-RF overlap count: 8
- LGBM-LR overlap count: 9

## 9. Spatial Impact
- With spatial accuracy/F1: 0.9356 / 0.9371
- Without spatial accuracy/F1: 0.9318 / 0.9334
- Spatial delta accuracy: 0.0037
- Spatial delta F1: 0.0037

## 10. Final Conclusion
- LightGBM offers strong nonlinear modeling with fast training and robust multiclass discrimination.
- Combined with SHAP and cross-model consistency checks, it is suitable for IEEE comparative reporting.