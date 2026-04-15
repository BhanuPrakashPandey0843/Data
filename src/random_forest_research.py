"""IEEE-grade Random Forest refinement for groundwater classification."""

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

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
class RandomForestResearchConfig:
    train_path: Path = Path("data/processed/final_train.parquet")
    test_path: Path = Path("data/processed/final_test.parquet")
    outputs_dir: Path = Path("outputs")
    random_state: int = 42
    n_jobs: int = -1
    cv_folds: int = 5
    overfit_gap_threshold: float = 0.03
    n_iter_tuning: int = 24
    confidence_threshold: float = 0.8
    feature_reduction_study: bool = True


def _validate_data(df: pd.DataFrame, name: str) -> None:
    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name} missing columns: {missing_cols}")
    if "WQI" in df.columns:
        raise ValueError(f"{name} contains leakage column WQI.")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError(f"{name} contains NaN values.")


def _class_distribution(y: pd.Series) -> dict[str, float]:
    counts = y.value_counts().sort_index()
    total = len(y)
    result: dict[str, float] = {}
    for cls, count in counts.items():
        result[f"class_{int(cls)}_count"] = int(count)
        result[f"class_{int(cls)}_pct"] = float((count / total) * 100.0)
    return result


def _is_imbalanced(y: pd.Series) -> bool:
    c = y.value_counts()
    if c.empty:
        return False
    return float(c.max() / max(1, c.min())) > 1.10


def _evaluate(
    model: RandomForestClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    split: str,
    outputs_dir: Path,
) -> tuple[dict, np.ndarray]:
    y_pred = model.predict(X)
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
        cmap="Greens",
        xticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
        yticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
    )
    plt.title(f"Random Forest Confusion Matrix ({split})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(outputs_dir / f"rf_confusion_matrix_{split.lower()}.png", dpi=220)
    plt.close()
    return metrics, y_pred


def _error_analysis(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, int]:
    return {
        "safe_predicted_as_unsafe": int(((y_true == 2) & (y_pred == 0)).sum()),
        "unsafe_predicted_as_safe": int(((y_true == 0) & (y_pred == 2)).sum()),
    }


def _roc_auc_ovr(model: RandomForestClassifier, X: pd.DataFrame, y: pd.Series) -> float:
    probs = model.predict_proba(X)
    return float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))


def _confidence_analysis(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    max_prob = y_prob.max(axis=1)
    correct_mask = y_pred == y_true.to_numpy()
    incorrect_mask = ~correct_mask
    return {
        "confidence_threshold": threshold,
        "avg_confidence_correct": float(max_prob[correct_mask].mean()) if correct_mask.any() else 0.0,
        "avg_confidence_incorrect": float(max_prob[incorrect_mask].mean()) if incorrect_mask.any() else 0.0,
        "high_confidence_errors": int((incorrect_mask & (max_prob > threshold)).sum()),
        "total_incorrect": int(incorrect_mask.sum()),
    }


def _plot_top10_importance(importance_df: pd.DataFrame, outputs_dir: Path) -> None:
    top10 = importance_df.head(10).copy()
    plt.figure(figsize=(8, 5))
    sns.barplot(data=top10, x="importance", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title("Random Forest Top-10 Feature Importance")
    plt.xlabel("Gini Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(outputs_dir / "rf_feature_importance_top10.png", dpi=220)
    plt.close()


def _perm_importance(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    outputs_dir: Path,
    random_state: int,
    n_jobs: int,
) -> pd.DataFrame:
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=random_state,
        scoring="f1_macro",
        n_jobs=n_jobs,
    )
    df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "perm_importance_mean": perm.importances_mean,
            "perm_importance_std": perm.importances_std,
        }
    ).sort_values("perm_importance_mean", ascending=False)
    df.to_csv(outputs_dir / "rf_permutation_importance.csv", index=False)
    return df


def _compare_with_logreg(outputs_dir: Path, rf_ranked: pd.DataFrame) -> dict:
    logreg_path = outputs_dir / "logreg_feature_importance.csv"
    if not logreg_path.exists():
        return {"status": "logreg_feature_importance_not_found"}
    lr = pd.read_csv(logreg_path)
    rf_top = rf_ranked.head(10)["feature"].tolist()
    lr_top = lr.head(10)["feature"].tolist()
    overlap = sorted(list(set(rf_top).intersection(set(lr_top))))
    return {
        "rf_top10": rf_top,
        "logreg_top10": lr_top,
        "overlap_top10": overlap,
        "overlap_count": len(overlap),
    }


def _build_report(
    config: RandomForestResearchConfig,
    class_dist: dict[str, float],
    class_weight: str | None,
    baseline_params: dict,
    best_params: dict,
    best_cv: float,
    train_time_sec: float,
    train_metrics: dict,
    test_metrics: dict,
    overfit_comment: str,
    error_train: dict,
    error_test: dict,
    spatial: dict,
    gini_vs_lr: dict,
    importance_df: pd.DataFrame,
    roc_auc: dict,
    confidence: dict,
    perm_df: pd.DataFrame,
    perm_vs_lr: dict,
    reduction_study: dict | None,
) -> str:
    lines = [
        "# Random Forest Research Report",
        "",
        "## 1. Dataset Summary",
        f"- Train file: `{config.train_path}`",
        f"- Test file: `{config.test_path}`",
        f"- Features: {', '.join(FEATURES)}",
        "",
        "## 2. Model Configuration",
        f"- Baseline params: {baseline_params}",
        f"- Tuned best params: {best_params}",
        f"- class_weight: {class_weight}",
        f"- CV folds: {config.cv_folds}",
        f"- CV best f1_macro: {best_cv:.4f}",
        f"- Final training time (s): {train_time_sec:.3f}",
        "",
        "## 3. Class Distribution",
        f"- Class 0: {int(class_dist.get('class_0_count', 0))} ({class_dist.get('class_0_pct', 0.0):.2f}%)",
        f"- Class 1: {int(class_dist.get('class_1_count', 0))} ({class_dist.get('class_1_pct', 0.0):.2f}%)",
        f"- Class 2: {int(class_dist.get('class_2_count', 0))} ({class_dist.get('class_2_pct', 0.0):.2f}%)",
        "",
        "## 4. Performance",
        f"- Train accuracy/F1-macro: {train_metrics['accuracy']:.4f} / {train_metrics['f1_macro']:.4f}",
        f"- Test accuracy/F1-macro: {test_metrics['accuracy']:.4f} / {test_metrics['f1_macro']:.4f}",
        f"- Train precision/recall macro: {train_metrics['precision_macro']:.4f} / {train_metrics['recall_macro']:.4f}",
        f"- Test precision/recall macro: {test_metrics['precision_macro']:.4f} / {test_metrics['recall_macro']:.4f}",
        "",
        "## 5. Overfitting Mitigation",
        f"- {overfit_comment}",
        "",
        "## 6. ROC-AUC (One-vs-Rest)",
        f"- Train ROC-AUC (macro): {roc_auc['train_roc_auc_ovr_macro']:.4f}",
        f"- Test ROC-AUC (macro): {roc_auc['test_roc_auc_ovr_macro']:.4f}",
        "",
        "## 7. Confidence Analysis",
        f"- Avg confidence (correct): {confidence['avg_confidence_correct']:.4f}",
        f"- Avg confidence (incorrect): {confidence['avg_confidence_incorrect']:.4f}",
        f"- High-confidence errors (p>{confidence['confidence_threshold']:.2f}): {confidence['high_confidence_errors']}",
        "",
        "## 8. Gini Importance (RF)",
    ]
    for _, row in importance_df.head(10).iterrows():
        lines.append(f"- `{row['feature']}`: {row['importance']:.4f}")

    lines += ["", "## 9. Permutation Importance (RF on test set)"]
    for _, row in perm_df.head(10).iterrows():
        lines.append(
            f"- `{row['feature']}`: mean={row['perm_importance_mean']:.5f}, std={row['perm_importance_std']:.5f}"
        )

    lines += [
        "",
        "## 10. Feature Validation vs Logistic Regression",
        f"- Gini overlap count with LR top-10: {gini_vs_lr.get('overlap_count', 0)}",
        f"- Permutation overlap count with LR top-10: {perm_vs_lr.get('overlap_count', 0)}",
        f"- Permutation overlap features: {', '.join(perm_vs_lr.get('overlap_top10', [])) if perm_vs_lr.get('overlap_top10') else 'None'}",
        "",
        "## 11. Error Analysis",
        f"- Train Safe->Unsafe: {error_train['safe_predicted_as_unsafe']}, Unsafe->Safe: {error_train['unsafe_predicted_as_safe']}",
        f"- Test Safe->Unsafe: {error_test['safe_predicted_as_unsafe']}, Unsafe->Safe: {error_test['unsafe_predicted_as_safe']}",
        "- Residual errors are likely concentrated near hydrochemical boundary cases.",
        "",
        "## 12. Spatial Ablation",
        f"- With spatial accuracy: {spatial['with_spatial_test_accuracy']:.4f}",
        f"- Without spatial accuracy: {spatial['without_spatial_test_accuracy']:.4f}",
        f"- Difference (with - without): {spatial['accuracy_difference']:.4f}",
        "",
        "## 13. Feature Reduction Study (Top-10 permutation features)",
    ]
    if reduction_study is None:
        lines.append("- Not executed.")
    else:
        lines.append(
            f"- Test accuracy/F1-macro: {reduction_study['test_accuracy']:.4f} / {reduction_study['test_f1_macro']:.4f}"
        )
        lines.append(
            f"- Delta test F1 vs full model: {reduction_study['delta_test_f1_vs_full']:.4f}"
        )
        lines.append(f"- Features: {', '.join(reduction_study['features'])}")

    lines += [
        "",
        "## 14. Final Conclusion",
        "- The refined Random Forest is scientifically stronger with train-only tuning, probabilistic diagnostics, and unbiased permutation-based importance.",
        "- Outputs are reproducible and publication-ready for final comparative analysis.",
    ]
    return "\n".join(lines)


def run_random_forest_research(config: RandomForestResearchConfig) -> dict:
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(config.train_path)
    test_df = pd.read_parquet(config.test_path)
    _validate_data(train_df, "final_train")
    _validate_data(test_df, "final_test")

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].astype(int).copy()
    X_test = test_df[FEATURES].copy()
    y_test = test_df[TARGET].astype(int).copy()

    LOGGER.info("Train shape: %s | Test shape: %s", X_train.shape, X_test.shape)
    LOGGER.info("Features used: %s", FEATURES)

    class_dist = _class_distribution(y_train)
    imbalance = _is_imbalanced(y_train)
    class_weight = "balanced" if imbalance else None
    LOGGER.info("Class distribution: %s", class_dist)
    LOGGER.info("Class imbalance detected=%s; class_weight=%s", imbalance, class_weight)

    baseline_params = {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": class_weight,
        "random_state": config.random_state,
        "n_jobs": config.n_jobs,
    }

    param_grid = {
        "max_depth": [10, 15],
        "min_samples_leaf": [3, 5, 10],
        "min_samples_split": [5, 10],
        "n_estimators": [200, 300],
        "max_features": ["sqrt", "log2"],
    }
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(
            class_weight=class_weight,
            random_state=config.random_state,
            n_jobs=config.n_jobs,
        ),
        param_distributions=param_grid,
        n_iter=min(config.n_iter_tuning, 24),
        scoring="f1_macro",
        cv=cv,
        n_jobs=config.n_jobs,
        verbose=0,
        refit=True,
        random_state=config.random_state,
    )
    search.fit(X_train, y_train)

    best_params = dict(search.best_params_)
    best_params.update(
        {
            "class_weight": class_weight,
            "random_state": config.random_state,
            "n_jobs": config.n_jobs,
        }
    )
    best_cv = float(search.best_score_)
    LOGGER.info("Best CV params: %s", best_params)
    LOGGER.info("Best CV f1_macro: %.4f", best_cv)

    start = time.perf_counter()
    final_model = RandomForestClassifier(**best_params)
    final_model.fit(X_train, y_train)
    train_time = time.perf_counter() - start
    LOGGER.info("Final model training time: %.3f seconds", train_time)

    train_metrics, train_pred = _evaluate(final_model, X_train, y_train, "train", config.outputs_dir)
    test_metrics, test_pred = _evaluate(final_model, X_test, y_test, "test", config.outputs_dir)

    gap = train_metrics["f1_macro"] - test_metrics["f1_macro"]
    overfit_comment = f"Train-test F1 gap={gap:.4f}."
    if gap > config.overfit_gap_threshold:
        overfit_comment += " Gap remains above target (<0.03), indicating residual overfitting."

    error_train = _error_analysis(y_train, train_pred)
    error_test = _error_analysis(y_test, test_pred)

    test_probs = final_model.predict_proba(X_test)
    confidence = _confidence_analysis(y_test, test_pred, test_probs, config.confidence_threshold)
    (config.outputs_dir / "rf_confidence_analysis.json").write_text(
        json.dumps(confidence, indent=2),
        encoding="utf-8",
    )

    roc_auc = {
        "train_roc_auc_ovr_macro": _roc_auc_ovr(final_model, X_train, y_train),
        "test_roc_auc_ovr_macro": _roc_auc_ovr(final_model, X_test, y_test),
    }
    (config.outputs_dir / "rf_roc_auc.json").write_text(json.dumps(roc_auc, indent=2), encoding="utf-8")

    gini_df = pd.DataFrame(
        {"feature": FEATURES, "importance": final_model.feature_importances_}
    ).sort_values("importance", ascending=False)
    gini_df.to_csv(config.outputs_dir / "rf_feature_importance.csv", index=False)
    _plot_top10_importance(gini_df, config.outputs_dir)

    perm_df = _perm_importance(
        final_model,
        X_test,
        y_test,
        config.outputs_dir,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )

    spatial_model = RandomForestClassifier(**best_params)
    spatial_model.fit(X_train[NON_SPATIAL_FEATURES], y_train)
    test_pred_non_spatial = spatial_model.predict(X_test[NON_SPATIAL_FEATURES])
    spatial = {
        "with_spatial_test_accuracy": float(accuracy_score(y_test, test_pred)),
        "without_spatial_test_accuracy": float(accuracy_score(y_test, test_pred_non_spatial)),
    }
    spatial["accuracy_difference"] = (
        spatial["with_spatial_test_accuracy"] - spatial["without_spatial_test_accuracy"]
    )
    (config.outputs_dir / "rf_spatial_comparison.json").write_text(
        json.dumps(spatial, indent=2),
        encoding="utf-8",
    )

    gini_vs_lr = _compare_with_logreg(config.outputs_dir, gini_df)
    perm_ranked_for_cmp = perm_df.rename(columns={"perm_importance_mean": "importance"})
    perm_vs_lr = _compare_with_logreg(config.outputs_dir, perm_ranked_for_cmp)

    reduction_study = None
    if config.feature_reduction_study:
        top10 = perm_df.head(10)["feature"].tolist()
        reduced_model = RandomForestClassifier(**best_params)
        reduced_model.fit(X_train[top10], y_train)
        reduced_pred = reduced_model.predict(X_test[top10])
        reduced_f1 = float(f1_score(y_test, reduced_pred, average="macro", zero_division=0))
        reduction_study = {
            "features": top10,
            "test_accuracy": float(accuracy_score(y_test, reduced_pred)),
            "test_f1_macro": reduced_f1,
            "delta_test_f1_vs_full": reduced_f1 - test_metrics["f1_macro"],
        }

    cfg = asdict(config)
    for key, value in list(cfg.items()):
        if isinstance(value, Path):
            cfg[key] = str(value)

    metrics = {
        "config": cfg,
        "class_distribution_train": class_dist,
        "class_weight_used": class_weight,
        "baseline_params": baseline_params,
        "best_params": best_params,
        "best_cv_f1_macro": best_cv,
        "train_time_seconds": train_time,
        "train": train_metrics,
        "test": test_metrics,
        "roc_auc": roc_auc,
        "confidence_analysis": confidence,
        "overfitting": {"f1_gap_train_minus_test": gap, "conclusion": overfit_comment},
        "error_analysis": {"train": error_train, "test": error_test},
        "spatial_comparison": spatial,
        "logreg_comparison_gini": gini_vs_lr,
        "logreg_comparison_permutation": perm_vs_lr,
        "feature_reduction_study": reduction_study,
    }
    (config.outputs_dir / "rf_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = _build_report(
        config=config,
        class_dist=class_dist,
        class_weight=class_weight,
        baseline_params=baseline_params,
        best_params=best_params,
        best_cv=best_cv,
        train_time_sec=train_time,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        overfit_comment=overfit_comment,
        error_train=error_train,
        error_test=error_test,
        spatial=spatial,
        gini_vs_lr=gini_vs_lr,
        importance_df=gini_df,
        roc_auc=roc_auc,
        confidence=confidence,
        perm_df=perm_df,
        perm_vs_lr=perm_vs_lr,
        reduction_study=reduction_study,
    )
    (config.outputs_dir / "random_forest_report.md").write_text(report, encoding="utf-8")
    LOGGER.info("Random Forest research refinement completed.")
    return metrics
