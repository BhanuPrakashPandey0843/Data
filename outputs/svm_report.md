# SVM Research Report

## 1. Model Design
- Compared two kernels: linear (separability test) and RBF (nonlinear boundary test).
- StandardScaler fit on train only, then applied to test.
- class_weight used: balanced

## 2. Hyperparameter Tuning (train-only CV)
- Linear best params/CV F1: {'C': 10.0} / 0.9387
- RBF best params/CV F1: {'C': 10.0, 'gamma': 0.1} / 0.9410
- Selected final model under simplicity principle: linear

## 3. Class Distribution
- Class 0: 10524 (25.12%)
- Class 1: 17533 (41.85%)
- Class 2: 13838 (33.03%)

## 4. Linear vs RBF Performance
- Linear train/test F1-macro: 0.9392 / 0.9312
- RBF train/test F1-macro: 0.9523 / 0.9302
- Linear train-test F1 gap/status: 0.0080 / within_target
- RBF train-test F1 gap/status: 0.0221 / within_target

## 5. ROC-AUC (OvR)
- Linear train/test ROC-AUC: 0.9930 / 0.9909
- RBF train/test ROC-AUC: 0.9950 / 0.9935

## 6. Confidence Analysis (selected model)
- Avg confidence (correct): 0.9531
- Avg confidence (incorrect): 0.7217
- High-confidence errors (p>0.80): 323

## 7. Linear SVM Interpretability
- Top-10 linear feature overlap with LR: 9
- Top-10 linear feature overlap with XGB SHAP: 8
- Top-10 linear feature overlap with LGBM SHAP: 9

## 8. Spatial Ablation (selected model)
- With spatial accuracy/F1: 0.9304 / 0.9312
- Without spatial accuracy/F1: 0.9269 / 0.9278
- Spatial delta accuracy: 0.0035
- Spatial delta F1: 0.0034

## 9. Final Conclusion
- This SVM study adds a rigorously scaled non-tree benchmark and directly tests linear separability vs nonlinear gains.
- Model choice follows scientific parsimony: choose linear unless nonlinear gains are materially higher.