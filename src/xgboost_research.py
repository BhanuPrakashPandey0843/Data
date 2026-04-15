"""IEEE-grade XGBoost pipeline for groundwater quality classification."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

LOGGER = logging.getLogger(__name__)

TARGET = "Label"
FEATURES = [
    "pH",
    "EC",
    "CO3",
    "HCO3",
    "Cl",
    "SO4",
    "NO3",
    "PO4",
    "TH",
    "Ca",
    "Mg",
    "Na",
    "K",
    "F",
    "SiO2",
    "Latitude",
    "Longitude",
]
NON_SPATIAL_FEATURES = [f for f in FEATURES if f not in {"Latitude", "Longitude"}]
CLASS_NAMES = [0, 1, 2]


@dataclass
class XGBoostResearchConfig:
    train_path: Path = Path("data/processed/final_train.parquet")
    test_path: Path = Path("data/processed/final_test.parquet")
    outputs_dir: Path = Path("outputs")
    random_state: int = 42
    n_jobs: int = -1
    cv_folds: int = 5
    n_iter_tuning: int = 10
    validation_size: float = 0.2
    early_stopping_rounds: int = 50
    confidence_threshold: float = 0.8
    overfit_gap_target: float = 0.03


def _validate(df: pd.DataFrame, name: str) -> None:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")
    if "WQI" in df.columns:
        raise ValueError(f"{name} contains leakage column WQI.")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError(f"{name} contains NaN values.")


def _class_distribution(y: pd.Series) -> dict[str, float]:
    counts = y.value_counts().sort_index()
    total = len(y)
    out: dict[str, float] = {}
    for cls, count in counts.items():
        out[f"class_{int(cls)}_count"] = int(count)
        out[f"class_{int(cls)}_pct"] = float((count / total) * 100.0)
    return out


def _has_imbalance(y: pd.Series) -> bool:
    c = y.value_counts()
    if c.empty:
        return False
    return float(c.max() / max(1, c.min())) > 1.10


def _evaluate(
    model: XGBClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    split: str,
    outputs_dir: Path,
) -> tuple[dict, np.ndarray, np.ndarray]:
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)
    cm = confusion_matrix(y, y_pred, labels=CLASS_NAMES)
    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision_macro": float(precision_score(y, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(y, y_pred, zero_division=0, output_dict=True),
        "confusion_matrix": cm.tolist(),
    }
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
        yticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
    )
    plt.title(f"XGBoost Confusion Matrix ({split})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(outputs_dir / f"xgb_confusion_matrix_{split.lower()}.png", dpi=220)
    plt.close()
    return metrics, y_pred, y_prob


def _confidence_analysis(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    max_prob = y_prob.max(axis=1)
    correct = y_pred == y_true.to_numpy()
    incorrect = ~correct
    return {
        "confidence_threshold": threshold,
        "avg_confidence_correct": float(max_prob[correct].mean()) if correct.any() else 0.0,
        "avg_confidence_incorrect": float(max_prob[incorrect].mean()) if incorrect.any() else 0.0,
        "high_confidence_errors": int((incorrect & (max_prob > threshold)).sum()),
        "total_incorrect": int(incorrect.sum()),
    }


def _error_analysis(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, int]:
    return {
        "safe_predicted_as_unsafe": int(((y_true == 2) & (y_pred == 0)).sum()),
        "unsafe_predicted_as_safe": int(((y_true == 0) & (y_pred == 2)).sum()),
    }


def _shap_analysis(model: XGBClassifier, X_test: pd.DataFrame, outputs_dir: Path) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Handle multiple SHAP output formats across SHAP/XGBoost versions.
    if isinstance(shap_values, list):
        # list[class] of (n_samples, n_features)
        stack = np.stack(shap_values, axis=-1)
        mean_abs = np.mean(np.abs(stack), axis=(0, 2))
        shap_for_plot = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            # (n_samples, n_features, n_classes)
            mean_abs = np.mean(np.abs(arr), axis=(0, 2))
            shap_for_plot = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        else:
            # (n_samples, n_features)
            mean_abs = np.mean(np.abs(arr), axis=0)
            shap_for_plot = arr

    # SHAP summary plot
    shap.summary_plot(shap_for_plot, X_test, show=False)
    plt.tight_layout()
    plt.savefig(outputs_dir / "xgb_shap_summary.png", dpi=220, bbox_inches="tight")
    plt.close()

    imp = pd.DataFrame({"feature": X_test.columns, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    )
    imp.to_csv(outputs_dir / "xgb_shap_importance.csv", index=False)
    return imp


def _compare_features(outputs_dir: Path, xgb_shap: pd.DataFrame) -> dict:
    rf_path = outputs_dir / "rf_permutation_importance.csv"
    lr_path = outputs_dir / "logreg_feature_importance.csv"
    cmp: dict = {}

    xgb_top = xgb_shap.head(10)["feature"].tolist()
    cmp["xgb_top10"] = xgb_top

    if rf_path.exists():
        rf = pd.read_csv(rf_path)
        rf_top = rf.head(10)["feature"].tolist()
        cmp["rf_perm_top10"] = rf_top
        cmp["xgb_rf_overlap"] = sorted(list(set(xgb_top).intersection(set(rf_top))))
        cmp["xgb_rf_overlap_count"] = len(cmp["xgb_rf_overlap"])
    if lr_path.exists():
        lr = pd.read_csv(lr_path)
        lr_top = lr.head(10)["feature"].tolist()
        cmp["lr_top10"] = lr_top
        cmp["xgb_lr_overlap"] = sorted(list(set(xgb_top).intersection(set(lr_top))))
        cmp["xgb_lr_overlap_count"] = len(cmp["xgb_lr_overlap"])
    return cmp


def _build_report(
    config: XGBoostResearchConfig,
    class_dist: dict[str, float],
    imbalance: bool,
    best_params: dict,
    best_cv: float,
    best_iteration: int | None,
    train_time: float,
    train_metrics: dict,
    test_metrics: dict,
    gap: float,
    roc_auc: dict,
    confidence: dict,
    error_test: dict,
    shap_imp: pd.DataFrame,
    feature_cmp: dict,
    spatial: dict,
) -> str:
    lines = [
        "# XGBoost Research Report",
        "",
        "## 1. Model Configuration",
        "- Objective: `multi:softprob`",
        "- Eval metric: `mlogloss`",
        "- Tree method: `hist`",
        f"- Tuned parameters: {best_params}",
        f"- Best CV F1-macro: {best_cv:.4f}",
        f"- Early stopping rounds: {config.early_stopping_rounds}",
        f"- Best iteration: {best_iteration}",
        "",
        "## 2. Dataset and Imbalance",
        f"- Class 0: {int(class_dist.get('class_0_count', 0))} ({class_dist.get('class_0_pct', 0.0):.2f}%)",
        f"- Class 1: {int(class_dist.get('class_1_count', 0))} ({class_dist.get('class_1_pct', 0.0):.2f}%)",
        f"- Class 2: {int(class_dist.get('class_2_count', 0))} ({class_dist.get('class_2_pct', 0.0):.2f}%)",
        f"- Imbalance handling via sample weighting: {imbalance}",
        "",
        "## 3. Final Performance",
        f"- Train accuracy/F1-macro: {train_metrics['accuracy']:.4f} / {train_metrics['f1_macro']:.4f}",
        f"- Test accuracy/F1-macro: {test_metrics['accuracy']:.4f} / {test_metrics['f1_macro']:.4f}",
        f"- Train precision/recall macro: {train_metrics['precision_macro']:.4f} / {train_metrics['recall_macro']:.4f}",
        f"- Test precision/recall macro: {test_metrics['precision_macro']:.4f} / {test_metrics['recall_macro']:.4f}",
        f"- Training time (s): {train_time:.3f}",
        "",
        "## 4. Overfitting Analysis",
        f"- Train-test F1 gap: {gap:.4f}",
        "- Target (<0.03) is ideal; higher values indicate residual overfitting requiring stronger regularization-depth trade-offs.",
        "",
        "## 5. ROC-AUC (OvR)",
        f"- Train ROC-AUC (macro): {roc_auc['train_roc_auc_ovr_macro']:.4f}",
        f"- Test ROC-AUC (macro): {roc_auc['test_roc_auc_ovr_macro']:.4f}",
        "",
        "## 6. Confidence Analysis",
        f"- Avg confidence (correct): {confidence['avg_confidence_correct']:.4f}",
        f"- Avg confidence (incorrect): {confidence['avg_confidence_incorrect']:.4f}",
        f"- High-confidence errors (p>{confidence['confidence_threshold']:.2f}): {confidence['high_confidence_errors']}",
        "",
        "## 7. SHAP Interpretation",
        "- Top SHAP drivers:",
    ]
    for _, row in shap_imp.head(10).iterrows():
        lines.append(f"- `{row['feature']}`: {row['mean_abs_shap']:.5f}")

    lines += [
        "",
        "## 8. Cross-Model Feature Consistency",
        f"- XGB vs RF permutation overlap count: {feature_cmp.get('xgb_rf_overlap_count', 0)}",
        f"- XGB vs LR overlap count: {feature_cmp.get('xgb_lr_overlap_count', 0)}",
        f"- XGB-RF overlap features: {', '.join(feature_cmp.get('xgb_rf_overlap', [])) if feature_cmp.get('xgb_rf_overlap') else 'None'}",
        f"- XGB-LR overlap features: {', '.join(feature_cmp.get('xgb_lr_overlap', [])) if feature_cmp.get('xgb_lr_overlap') else 'None'}",
        "",
        "## 9. Error and Spatial Analysis",
        f"- Test Safe->Unsafe: {error_test['safe_predicted_as_unsafe']}",
        f"- Test Unsafe->Safe: {error_test['unsafe_predicted_as_safe']}",
        f"- Spatial with/without accuracy: {spatial['with_spatial_test_accuracy']:.4f} / {spatial['without_spatial_test_accuracy']:.4f}",
        f"- Spatial accuracy difference: {spatial['accuracy_difference']:.4f}",
        "",
        "## 10. Final Conclusion",
        "- The tuned XGBoost model provides strong nonlinear predictive capacity with robust probabilistic discrimination and transparent SHAP-based interpretation.",
        "- Combined with temporal split discipline and leakage-safe training, this model is suitable as the final high-priority benchmark in comparative IEEE analysis.",
    ]
    return "\n".join(lines)


def run_xgboost_research(config: XGBoostResearchConfig) -> dict:
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(config.train_path)
    test_df = pd.read_parquet(config.test_path)
    _validate(train_df, "final_train")
    _validate(test_df, "final_test")

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].astype(int).copy()
    X_test = test_df[FEATURES].copy()
    y_test = test_df[TARGET].astype(int).copy()
    LOGGER.info("Train shape: %s | Test shape: %s", X_train.shape, X_test.shape)
    LOGGER.info("Features: %s", FEATURES)

    class_dist = _class_distribution(y_train)
    imbalance = _has_imbalance(y_train)
    sample_weight_train = compute_sample_weight(class_weight="balanced", y=y_train)
    LOGGER.info("Class distribution: %s", class_dist)
    LOGGER.info("Class imbalance detected=%s (using sample weights).", imbalance)

    # Controlled randomized search over specified parameter ranges.
    param_space = {
        "n_estimators": [300, 500, 700],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "gamma": [0.0, 0.1, 0.3],
        "reg_alpha": [0.0, 0.1, 1.0],
        "reg_lambda": [1.0, 5.0, 10.0],
    }
    base_estimator = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    search = RandomizedSearchCV(
        estimator=base_estimator,
        param_distributions=param_space,
        n_iter=config.n_iter_tuning,
        scoring="f1_macro",
        cv=cv,
        n_jobs=config.n_jobs,
        random_state=config.random_state,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train, sample_weight=sample_weight_train)
    best_params = dict(search.best_params_)
    best_cv = float(search.best_score_)
    LOGGER.info("Best CV params: %s", best_params)
    LOGGER.info("Best CV f1_macro: %.4f", best_cv)

    # Early stopping with train/validation split.
    X_sub, X_val, y_sub, y_val = train_test_split(
        X_train,
        y_train,
        test_size=config.validation_size,
        random_state=config.random_state,
        stratify=y_train,
    )
    w_sub = compute_sample_weight(class_weight="balanced", y=y_sub)
    w_val = compute_sample_weight(class_weight="balanced", y=y_val)

    final_model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        early_stopping_rounds=config.early_stopping_rounds,
        **best_params,
    )

    start = time.perf_counter()
    final_model.fit(
        X_sub,
        y_sub,
        sample_weight=w_sub,
        eval_set=[(X_val, y_val)],
        sample_weight_eval_set=[w_val],
        verbose=False,
    )
    train_time = time.perf_counter() - start
    best_iteration = int(getattr(final_model, "best_iteration", -1))
    LOGGER.info("Final XGBoost training completed in %.3f seconds.", train_time)
    LOGGER.info("Best iteration: %s", best_iteration)

    train_metrics, train_pred, train_prob = _evaluate(final_model, X_train, y_train, "train", config.outputs_dir)
    test_metrics, test_pred, test_prob = _evaluate(final_model, X_test, y_test, "test", config.outputs_dir)

    gap = float(train_metrics["f1_macro"] - test_metrics["f1_macro"])
    error_train = _error_analysis(y_train, train_pred)
    error_test = _error_analysis(y_test, test_pred)
    confidence = _confidence_analysis(y_test, test_pred, test_prob, config.confidence_threshold)
    roc_auc = {
        "train_roc_auc_ovr_macro": float(
            roc_auc_score(y_train, train_prob, multi_class="ovr", average="macro")
        ),
        "test_roc_auc_ovr_macro": float(
            roc_auc_score(y_test, test_prob, multi_class="ovr", average="macro")
        ),
    }
    (config.outputs_dir / "xgb_confidence_analysis.json").write_text(
        json.dumps(confidence, indent=2),
        encoding="utf-8",
    )
    (config.outputs_dir / "xgb_roc_auc.json").write_text(json.dumps(roc_auc, indent=2), encoding="utf-8")

    shap_imp = _shap_analysis(final_model, X_test, config.outputs_dir)
    feature_cmp = _compare_features(config.outputs_dir, shap_imp)

    # Spatial ablation with same tuned setup + early stopping.
    X_sub_ns = X_sub[NON_SPATIAL_FEATURES]
    X_val_ns = X_val[NON_SPATIAL_FEATURES]
    X_test_ns = X_test[NON_SPATIAL_FEATURES]
    spatial_model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        early_stopping_rounds=config.early_stopping_rounds,
        **best_params,
    )
    spatial_model.fit(
        X_sub_ns,
        y_sub,
        sample_weight=w_sub,
        eval_set=[(X_val_ns, y_val)],
        sample_weight_eval_set=[w_val],
        verbose=False,
    )
    spatial_pred = spatial_model.predict(X_test_ns)
    spatial = {
        "with_spatial_test_accuracy": float(test_metrics["accuracy"]),
        "without_spatial_test_accuracy": float(accuracy_score(y_test, spatial_pred)),
    }
    spatial["accuracy_difference"] = (
        spatial["with_spatial_test_accuracy"] - spatial["without_spatial_test_accuracy"]
    )
    (config.outputs_dir / "xgb_spatial_comparison.json").write_text(
        json.dumps(spatial, indent=2),
        encoding="utf-8",
    )

    cfg = asdict(config)
    for key, value in list(cfg.items()):
        if isinstance(value, Path):
            cfg[key] = str(value)

    metrics = {
        "config": cfg,
        "class_distribution_train": class_dist,
        "best_params": best_params,
        "best_cv_f1_macro": best_cv,
        "best_iteration": best_iteration,
        "train_time_seconds": train_time,
        "train": train_metrics,
        "test": test_metrics,
        "roc_auc": roc_auc,
        "confidence_analysis": confidence,
        "overfitting": {
            "f1_gap_train_minus_test": gap,
            "target_gap": config.overfit_gap_target,
        },
        "error_analysis": {"train": error_train, "test": error_test},
        "feature_consistency": feature_cmp,
        "spatial_comparison": spatial,
    }
    (config.outputs_dir / "xgb_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = _build_report(
        config=config,
        class_dist=class_dist,
        imbalance=imbalance,
        best_params=best_params,
        best_cv=best_cv,
        best_iteration=best_iteration,
        train_time=train_time,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        gap=gap,
        roc_auc=roc_auc,
        confidence=confidence,
        error_test=error_test,
        shap_imp=shap_imp,
        feature_cmp=feature_cmp,
        spatial=spatial,
    )
    (config.outputs_dir / "xgboost_report.md").write_text(report, encoding="utf-8")
    LOGGER.info("XGBoost research pipeline completed.")
    return metrics
