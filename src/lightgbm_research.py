"""Publication-grade LightGBM pipeline for groundwater quality classification."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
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
LEAKAGE_TOKENS = {"wqi"}


@dataclass
class LightGBMResearchConfig:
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
        raise ValueError(f"{name} missing required columns: {missing}")
    lower_cols = {c.lower() for c in df.columns}
    found_leakage = sorted(token for token in LEAKAGE_TOKENS if token in lower_cols)
    if found_leakage:
        raise ValueError(f"{name} contains leakage columns: {found_leakage}")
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


def _is_imbalanced(y: pd.Series) -> bool:
    c = y.value_counts()
    if c.empty:
        return False
    return float(c.max() / max(1, c.min())) > 1.10


def _feature_consistency(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_features = [c for c in train_df.columns if c in FEATURES]
    test_features = [c for c in test_df.columns if c in FEATURES]
    if train_features != FEATURES:
        raise ValueError(
            f"Train feature mismatch. Expected ordered features {FEATURES}, got {train_features}"
        )
    if test_features != FEATURES:
        raise ValueError(
            f"Test feature mismatch. Expected ordered features {FEATURES}, got {test_features}"
        )


def _evaluate(
    model: LGBMClassifier,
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
        cmap="Oranges",
        xticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
        yticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
    )
    plt.title(f"LightGBM Confusion Matrix ({split})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(outputs_dir / f"lgbm_confusion_matrix_{split.lower()}.png", dpi=220)
    plt.close()
    return metrics, y_pred, y_prob


def _confidence_analysis(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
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


def _feature_importance(model: LGBMClassifier, outputs_dir: Path) -> pd.DataFrame:
    gain = model.booster_.feature_importance(importance_type="gain")
    split = model.booster_.feature_importance(importance_type="split")
    df = pd.DataFrame({"feature": FEATURES, "gain_importance": gain, "split_importance": split})
    df = df.sort_values("gain_importance", ascending=False).reset_index(drop=True)
    df.to_csv(outputs_dir / "lgbm_feature_importance.csv", index=False)

    top10 = df.head(10)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=top10, x="gain_importance", y="feature", hue="feature", legend=False, palette="magma")
    plt.title("LightGBM Top-10 Gain Importance")
    plt.xlabel("Gain Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(outputs_dir / "lgbm_feature_importance_top10.png", dpi=220)
    plt.close()
    return df


def _shap_analysis(model: LGBMClassifier, X_test: pd.DataFrame, outputs_dir: Path) -> pd.DataFrame:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    if isinstance(shap_values, list):
        stack = np.stack(shap_values, axis=-1)
        mean_abs = np.mean(np.abs(stack), axis=(0, 2))
        plot_vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            mean_abs = np.mean(np.abs(arr), axis=(0, 2))
            plot_vals = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        else:
            mean_abs = np.mean(np.abs(arr), axis=0)
            plot_vals = arr

    shap.summary_plot(plot_vals, X_test, show=False)
    plt.tight_layout()
    plt.savefig(outputs_dir / "lgbm_shap_summary.png", dpi=220, bbox_inches="tight")
    plt.close()

    imp = pd.DataFrame({"feature": X_test.columns, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    )
    imp.to_csv(outputs_dir / "lgbm_shap_importance.csv", index=False)
    return imp


def _compare_features(outputs_dir: Path, lgbm_shap: pd.DataFrame) -> dict:
    out: dict = {"lgbm_top10": lgbm_shap.head(10)["feature"].tolist()}

    xgb_path = outputs_dir / "xgb_shap_importance.csv"
    rf_path = outputs_dir / "rf_permutation_importance.csv"
    lr_path = outputs_dir / "logreg_feature_importance.csv"

    if xgb_path.exists():
        xgb = pd.read_csv(xgb_path)
        xgb_top = xgb.head(10)["feature"].tolist()
        out["xgb_top10"] = xgb_top
        out["lgbm_xgb_overlap"] = sorted(list(set(out["lgbm_top10"]).intersection(set(xgb_top))))
        out["lgbm_xgb_overlap_count"] = len(out["lgbm_xgb_overlap"])
    if rf_path.exists():
        rf = pd.read_csv(rf_path)
        rf_top = rf.head(10)["feature"].tolist()
        out["rf_perm_top10"] = rf_top
        out["lgbm_rf_overlap"] = sorted(list(set(out["lgbm_top10"]).intersection(set(rf_top))))
        out["lgbm_rf_overlap_count"] = len(out["lgbm_rf_overlap"])
    if lr_path.exists():
        lr = pd.read_csv(lr_path)
        lr_top = lr.head(10)["feature"].tolist()
        out["lr_top10"] = lr_top
        out["lgbm_lr_overlap"] = sorted(list(set(out["lgbm_top10"]).intersection(set(lr_top))))
        out["lgbm_lr_overlap_count"] = len(out["lgbm_lr_overlap"])
    return out


def _extract_tuning_summary(search: RandomizedSearchCV, top_k: int = 10) -> list[dict]:
    cv_df = pd.DataFrame(search.cv_results_)
    keep_cols = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_fit_time",
        "mean_score_time",
    ]
    param_cols = [c for c in cv_df.columns if c.startswith("param_")]
    ranked = cv_df.sort_values("rank_test_score", ascending=True).head(top_k)
    records: list[dict] = []
    for _, row in ranked[keep_cols + param_cols].iterrows():
        record = {k: (float(row[k]) if k != "rank_test_score" else int(row[k])) for k in keep_cols}
        for pcol in param_cols:
            key = pcol.replace("param_", "")
            val = row[pcol]
            if hasattr(val, "item"):
                val = val.item()
            record[key] = val
        records.append(record)
    return records


def _save_learning_curve(model: LGBMClassifier, outputs_dir: Path) -> dict[str, list[float]]:
    evals = model.evals_result_
    if not evals:
        return {}
    # LightGBM sklearn wrapper stores metric history in evals_result_.
    metric_history = evals.get("valid_0", {})
    curves: dict[str, list[float]] = {}
    for metric_name, values in metric_history.items():
        curves[f"valid_0_{metric_name}"] = [float(v) for v in values]
    (outputs_dir / "lgbm_learning_curve.json").write_text(
        json.dumps(curves, indent=2),
        encoding="utf-8",
    )
    return curves


def _build_report(
    config: LightGBMResearchConfig,
    class_dist: dict[str, float],
    best_params: dict,
    best_cv: float,
    best_iter: int | None,
    train_time: float,
    train_metrics: dict,
    test_metrics: dict,
    gap: float,
    roc_auc: dict,
    confidence: dict,
    shap_imp: pd.DataFrame,
    feature_cmp: dict,
    spatial: dict,
    overfit_analysis: dict,
) -> str:
    lines = [
        "# LightGBM Research Report",
        "",
        "## 1. Model Configuration",
        "- Objective: `multiclass`",
        "- Metric: `multi_logloss`",
        "- Boosting type: `gbdt`",
        f"- Best tuned parameters: {best_params}",
        f"- Best CV F1-macro: {best_cv:.4f}",
        f"- Early stopping rounds: {config.early_stopping_rounds}",
        f"- Best iteration: {best_iter}",
        "",
        "## 2. Dataset Summary",
        f"- Class 0: {int(class_dist.get('class_0_count', 0))} ({class_dist.get('class_0_pct', 0.0):.2f}%)",
        f"- Class 1: {int(class_dist.get('class_1_count', 0))} ({class_dist.get('class_1_pct', 0.0):.2f}%)",
        f"- Class 2: {int(class_dist.get('class_2_count', 0))} ({class_dist.get('class_2_pct', 0.0):.2f}%)",
        "",
        "## 3. Performance",
        f"- Train accuracy/F1-macro: {train_metrics['accuracy']:.4f} / {train_metrics['f1_macro']:.4f}",
        f"- Test accuracy/F1-macro: {test_metrics['accuracy']:.4f} / {test_metrics['f1_macro']:.4f}",
        f"- Train precision/recall macro: {train_metrics['precision_macro']:.4f} / {train_metrics['recall_macro']:.4f}",
        f"- Test precision/recall macro: {test_metrics['precision_macro']:.4f} / {test_metrics['recall_macro']:.4f}",
        f"- Training time (s): {train_time:.3f}",
        "",
        "## 4. Overfitting Discussion",
        f"- Train-test F1 gap: {gap:.4f}",
        f"- Gap target: {config.overfit_gap_target:.4f}",
        f"- Gap status: {overfit_analysis['status']}",
        f"- Recommended next regularization actions: {', '.join(overfit_analysis['recommended_actions'])}",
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
        "- Top SHAP features:",
    ]
    for _, row in shap_imp.head(10).iterrows():
        lines.append(f"- `{row['feature']}`: {row['mean_abs_shap']:.5f}")

    lines += [
        "",
        "## 8. Feature Consistency Across Models",
        f"- LGBM-XGB overlap count: {feature_cmp.get('lgbm_xgb_overlap_count', 0)}",
        f"- LGBM-RF overlap count: {feature_cmp.get('lgbm_rf_overlap_count', 0)}",
        f"- LGBM-LR overlap count: {feature_cmp.get('lgbm_lr_overlap_count', 0)}",
        "",
        "## 9. Spatial Impact",
        f"- With spatial accuracy/F1: {spatial['with_spatial_test_accuracy']:.4f} / {spatial['with_spatial_test_f1_macro']:.4f}",
        f"- Without spatial accuracy/F1: {spatial['without_spatial_test_accuracy']:.4f} / {spatial['without_spatial_test_f1_macro']:.4f}",
        f"- Spatial delta accuracy: {spatial['accuracy_difference']:.4f}",
        f"- Spatial delta F1: {spatial['f1_difference']:.4f}",
        "",
        "## 10. Final Conclusion",
        "- LightGBM offers strong nonlinear modeling with fast training and robust multiclass discrimination.",
        "- Combined with SHAP and cross-model consistency checks, it is suitable for IEEE comparative reporting.",
    ]
    return "\n".join(lines)


def run_lightgbm_research(config: LightGBMResearchConfig) -> dict:
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(config.train_path)
    test_df = pd.read_parquet(config.test_path)
    _validate(train_df, "final_train")
    _validate(test_df, "final_test")
    _feature_consistency(train_df, test_df)

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].astype(int).copy()
    X_test = test_df[FEATURES].copy()
    y_test = test_df[TARGET].astype(int).copy()
    LOGGER.info("Train shape: %s | Test shape: %s", X_train.shape, X_test.shape)
    LOGGER.info("Features: %s", FEATURES)

    class_dist = _class_distribution(y_train)
    imbalance = _is_imbalanced(y_train)
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train) if imbalance else None
    LOGGER.info("Class distribution: %s", class_dist)
    LOGGER.info(
        "Class imbalance detected=%s (sample weighting enabled=%s).",
        imbalance,
        imbalance,
    )

    param_space = {
        "n_estimators": [300, 500, 700],
        "learning_rate": [0.01, 0.05, 0.1],
        "num_leaves": [31, 50, 70],
        "max_depth": [-1, 10, 15],
        "min_child_samples": [20, 40, 60],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "reg_alpha": [0.0, 0.1, 1.0],
        "reg_lambda": [1.0, 5.0, 10.0],
    }

    base_model = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        metric="multi_logloss",
        boosting_type="gbdt",
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        verbose=-1,
    )
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.random_state)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_space,
        n_iter=config.n_iter_tuning,
        scoring="f1_macro",
        cv=cv,
        n_jobs=config.n_jobs,
        random_state=config.random_state,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train, sample_weight=sample_weight)
    best_params = dict(search.best_params_)
    best_cv = float(search.best_score_)
    tuning_top10 = _extract_tuning_summary(search, top_k=10)
    LOGGER.info("Best CV params: %s", best_params)
    LOGGER.info("Best CV f1_macro: %.4f", best_cv)

    X_sub, X_val, y_sub, y_val = train_test_split(
        X_train,
        y_train,
        test_size=config.validation_size,
        random_state=config.random_state,
        stratify=y_train,
    )
    w_sub = compute_sample_weight(class_weight="balanced", y=y_sub) if imbalance else None
    w_val = compute_sample_weight(class_weight="balanced", y=y_val) if imbalance else None

    final_model = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        metric="multi_logloss",
        boosting_type="gbdt",
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        verbose=-1,
        **best_params,
    )
    start = time.perf_counter()
    final_model.fit(
        X_sub,
        y_sub,
        sample_weight=w_sub,
        eval_set=[(X_val, y_val)],
        eval_sample_weight=[w_val] if w_val is not None else None,
        callbacks=[lgb.early_stopping(stopping_rounds=config.early_stopping_rounds, verbose=False)],
    )
    train_time = time.perf_counter() - start
    best_iter = int(getattr(final_model, "best_iteration_", -1))
    learning_curve = _save_learning_curve(final_model, config.outputs_dir)
    LOGGER.info("Final LightGBM training completed in %.3f seconds.", train_time)
    LOGGER.info("Best iteration: %s", best_iter)

    train_metrics, train_pred, train_prob = _evaluate(final_model, X_train, y_train, "train", config.outputs_dir)
    test_metrics, test_pred, test_prob = _evaluate(final_model, X_test, y_test, "test", config.outputs_dir)

    roc_auc = {
        "train_roc_auc_ovr_macro": float(roc_auc_score(y_train, train_prob, multi_class="ovr", average="macro")),
        "test_roc_auc_ovr_macro": float(roc_auc_score(y_test, test_prob, multi_class="ovr", average="macro")),
    }
    (config.outputs_dir / "lgbm_roc_auc.json").write_text(json.dumps(roc_auc, indent=2), encoding="utf-8")

    confidence = _confidence_analysis(y_test, test_pred, test_prob, config.confidence_threshold)
    (config.outputs_dir / "lgbm_confidence_analysis.json").write_text(
        json.dumps(confidence, indent=2),
        encoding="utf-8",
    )

    error_train = _error_analysis(y_train, train_pred)
    error_test = _error_analysis(y_test, test_pred)
    gap = float(train_metrics["f1_macro"] - test_metrics["f1_macro"])
    overfit_analysis = {
        "f1_gap_train_minus_test": gap,
        "target_gap": config.overfit_gap_target,
        "status": "within_target" if gap <= config.overfit_gap_target else "above_target",
        "recommended_actions": (
            ["maintain_current_regularization"]
            if gap <= config.overfit_gap_target
            else ["reduce_num_leaves", "increase_min_child_samples", "increase_reg_alpha_or_reg_lambda"]
        ),
    }

    feat_imp = _feature_importance(final_model, config.outputs_dir)
    shap_imp = _shap_analysis(final_model, X_test, config.outputs_dir)
    feature_cmp = _compare_features(config.outputs_dir, shap_imp)

    # Spatial ablation
    spatial_model = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        metric="multi_logloss",
        boosting_type="gbdt",
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        verbose=-1,
        **best_params,
    )
    spatial_model.fit(
        X_sub[NON_SPATIAL_FEATURES],
        y_sub,
        sample_weight=w_sub,
        eval_set=[(X_val[NON_SPATIAL_FEATURES], y_val)],
        eval_sample_weight=[w_val] if w_val is not None else None,
        callbacks=[lgb.early_stopping(stopping_rounds=config.early_stopping_rounds, verbose=False)],
    )
    spatial_pred = spatial_model.predict(X_test[NON_SPATIAL_FEATURES])
    spatial = {
        "with_spatial_test_accuracy": float(test_metrics["accuracy"]),
        "without_spatial_test_accuracy": float(accuracy_score(y_test, spatial_pred)),
        "with_spatial_test_f1_macro": float(test_metrics["f1_macro"]),
        "without_spatial_test_f1_macro": float(f1_score(y_test, spatial_pred, average="macro", zero_division=0)),
    }
    spatial["accuracy_difference"] = (
        spatial["with_spatial_test_accuracy"] - spatial["without_spatial_test_accuracy"]
    )
    spatial["f1_difference"] = spatial["with_spatial_test_f1_macro"] - spatial["without_spatial_test_f1_macro"]
    (config.outputs_dir / "lgbm_spatial_comparison.json").write_text(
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
        "top_cv_trials": tuning_top10,
        "best_iteration": best_iter,
        "train_time_seconds": train_time,
        "learning_curve": learning_curve,
        "train": train_metrics,
        "test": test_metrics,
        "roc_auc": roc_auc,
        "confidence_analysis": confidence,
        "overfitting": overfit_analysis,
        "error_analysis": {"train": error_train, "test": error_test},
        "feature_consistency": feature_cmp,
        "spatial_comparison": spatial,
    }
    (config.outputs_dir / "lgbm_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = _build_report(
        config=config,
        class_dist=class_dist,
        best_params=best_params,
        best_cv=best_cv,
        best_iter=best_iter,
        train_time=train_time,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        gap=gap,
        roc_auc=roc_auc,
        confidence=confidence,
        shap_imp=shap_imp,
        feature_cmp=feature_cmp,
        spatial=spatial,
        overfit_analysis=overfit_analysis,
    )
    (config.outputs_dir / "lightgbm_report.md").write_text(report, encoding="utf-8")
    LOGGER.info("LightGBM research pipeline completed.")
    return metrics
