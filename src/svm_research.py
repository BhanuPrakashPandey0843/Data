"""Publication-grade SVM pipeline for groundwater quality classification."""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
class SVMResearchConfig:
    train_path: Path = Path("data/processed/final_train.parquet")
    test_path: Path = Path("data/processed/final_test.parquet")
    outputs_dir: Path = Path("outputs")
    random_state: int = 42
    cv_folds: int = 5
    overfit_gap_target: float = 0.03
    confidence_threshold: float = 0.8
    simplicity_margin: float = 0.005


def _validate(df: pd.DataFrame, name: str) -> None:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
    lower_cols = {c.lower() for c in df.columns}
    leakage_found = sorted([token for token in LEAKAGE_TOKENS if token in lower_cols])
    if leakage_found:
        raise ValueError(f"{name} contains leakage columns: {leakage_found}")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError(f"{name} contains NaN values.")


def _check_feature_consistency(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    train_cols = [c for c in train_df.columns if c in FEATURES]
    test_cols = [c for c in test_df.columns if c in FEATURES]
    if train_cols != FEATURES:
        raise ValueError(f"Train feature mismatch. Expected {FEATURES}, got {train_cols}")
    if test_cols != FEATURES:
        raise ValueError(f"Test feature mismatch. Expected {FEATURES}, got {test_cols}")


def _class_distribution(y: pd.Series) -> dict[str, float]:
    counts = y.value_counts().sort_index()
    total = len(y)
    out: dict[str, float] = {}
    for cls, count in counts.items():
        out[f"class_{int(cls)}_count"] = int(count)
        out[f"class_{int(cls)}_pct"] = float((count / total) * 100.0)
    return out


def _is_imbalanced(y: pd.Series) -> bool:
    counts = y.value_counts()
    if counts.empty:
        return False
    return float(counts.max() / max(1, counts.min())) > 1.10


def _evaluate(
    model: SVC,
    X_scaled: np.ndarray,
    y: pd.Series,
    split_name: str,
    outputs_dir: Path,
    prefix: str,
) -> tuple[dict, np.ndarray, np.ndarray]:
    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)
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
        cmap="coolwarm",
        xticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
        yticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
    )
    plt.title(f"{prefix.upper()} Confusion Matrix ({split_name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(outputs_dir / f"{prefix}_confusion_matrix_{split_name.lower()}.png", dpi=220)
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


def _model_roc_auc(y_true: pd.Series, y_prob: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))


def _fit_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_weight: str | None,
    random_state: int,
    cv_folds: int,
) -> dict[str, dict]:
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    linear_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="linear", class_weight=class_weight, probability=False, random_state=random_state)),
        ]
    )
    linear_search = GridSearchCV(
        estimator=linear_pipeline,
        param_grid={"svc__C": [0.1, 1, 10]},
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    linear_search.fit(X_train, y_train)

    rbf_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel="rbf", class_weight=class_weight, probability=False, random_state=random_state)),
        ]
    )
    rbf_search = GridSearchCV(
        estimator=rbf_pipeline,
        param_grid={"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.1, 0.01]},
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    rbf_search.fit(X_train, y_train)

    def _top_results(search: GridSearchCV, top_k: int = 5) -> list[dict]:
        cv_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(top_k)
        rows: list[dict] = []
        for _, row in cv_df.iterrows():
            rec = {
                "rank_test_score": int(row["rank_test_score"]),
                "mean_test_score": float(row["mean_test_score"]),
                "std_test_score": float(row["std_test_score"]),
            }
            for col in cv_df.columns:
                if col.startswith("param_"):
                    key = col.replace("param_", "")
                    val = row[col]
                    if hasattr(val, "item"):
                        val = val.item()
                    rec[key] = val
            rows.append(rec)
        return rows

    return {
        "linear": {
            "best_params": {"C": float(linear_search.best_params_["svc__C"])},
            "best_cv_f1_macro": float(linear_search.best_score_),
            "top_trials": _top_results(linear_search),
        },
        "rbf": {
            "best_params": {
                "C": float(rbf_search.best_params_["svc__C"]),
                "gamma": rbf_search.best_params_["svc__gamma"],
            },
            "best_cv_f1_macro": float(rbf_search.best_score_),
            "top_trials": _top_results(rbf_search),
        },
    }


def _train_final_model(
    kernel: str,
    params: dict,
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    class_weight: str | None,
    random_state: int,
) -> tuple[SVC, float]:
    model = SVC(
        kernel=kernel,
        class_weight=class_weight,
        probability=True,
        random_state=random_state,
        **params,
    )
    start = time.perf_counter()
    model.fit(X_train_scaled, y_train)
    train_time = time.perf_counter() - start
    return model, train_time


def _linear_importance(model: SVC, features: list[str], outputs_dir: Path) -> pd.DataFrame:
    coef = model.coef_  # shape: [classes, features] for one-vs-one.
    # Aggregate absolute coefficient strength across all binary decision functions.
    mean_abs = np.mean(np.abs(coef), axis=0)
    df = pd.DataFrame({"feature": features, "mean_abs_coef": mean_abs}).sort_values(
        "mean_abs_coef", ascending=False
    )
    df.to_csv(outputs_dir / "svm_feature_importance.csv", index=False)
    return df


def _feature_consistency(outputs_dir: Path, svm_linear_imp: pd.DataFrame) -> dict:
    out = {"svm_linear_top10": svm_linear_imp.head(10)["feature"].tolist()}
    logreg_path = outputs_dir / "logreg_feature_importance.csv"
    xgb_path = outputs_dir / "xgb_shap_importance.csv"
    lgbm_path = outputs_dir / "lgbm_shap_importance.csv"
    if logreg_path.exists():
        logreg_top = pd.read_csv(logreg_path).head(10)["feature"].tolist()
        out["logreg_top10"] = logreg_top
        out["svm_logreg_overlap"] = sorted(list(set(out["svm_linear_top10"]).intersection(set(logreg_top))))
        out["svm_logreg_overlap_count"] = len(out["svm_logreg_overlap"])
    if xgb_path.exists():
        xgb_top = pd.read_csv(xgb_path).head(10)["feature"].tolist()
        out["xgb_top10"] = xgb_top
        out["svm_xgb_overlap"] = sorted(list(set(out["svm_linear_top10"]).intersection(set(xgb_top))))
        out["svm_xgb_overlap_count"] = len(out["svm_xgb_overlap"])
    if lgbm_path.exists():
        lgbm_top = pd.read_csv(lgbm_path).head(10)["feature"].tolist()
        out["lgbm_top10"] = lgbm_top
        out["svm_lgbm_overlap"] = sorted(list(set(out["svm_linear_top10"]).intersection(set(lgbm_top))))
        out["svm_lgbm_overlap_count"] = len(out["svm_lgbm_overlap"])
    return out


def _overfit_status(gap: float, target: float) -> str:
    if gap < 0:
        return "possible_underfitting_or_distribution_shift"
    if gap <= target:
        return "within_target"
    return "above_target"


def _build_report(
    config: SVMResearchConfig,
    class_dist: dict[str, float],
    class_weight: str | None,
    tuning: dict,
    chosen_model: str,
    linear_train: dict,
    linear_test: dict,
    rbf_train: dict,
    rbf_test: dict,
    roc_auc: dict,
    confidence: dict,
    feature_cmp: dict,
    spatial: dict,
) -> str:
    linear_gap = linear_train["f1_macro"] - linear_test["f1_macro"]
    rbf_gap = rbf_train["f1_macro"] - rbf_test["f1_macro"]
    return "\n".join(
        [
            "# SVM Research Report",
            "",
            "## 1. Model Design",
            "- Compared two kernels: linear (separability test) and RBF (nonlinear boundary test).",
            "- StandardScaler fit on train only, then applied to test.",
            f"- class_weight used: {class_weight}",
            "",
            "## 2. Hyperparameter Tuning (train-only CV)",
            f"- Linear best params/CV F1: {tuning['linear']['best_params']} / {tuning['linear']['best_cv_f1_macro']:.4f}",
            f"- RBF best params/CV F1: {tuning['rbf']['best_params']} / {tuning['rbf']['best_cv_f1_macro']:.4f}",
            f"- Selected final model under simplicity principle: {chosen_model}",
            "",
            "## 3. Class Distribution",
            f"- Class 0: {int(class_dist.get('class_0_count', 0))} ({class_dist.get('class_0_pct', 0.0):.2f}%)",
            f"- Class 1: {int(class_dist.get('class_1_count', 0))} ({class_dist.get('class_1_pct', 0.0):.2f}%)",
            f"- Class 2: {int(class_dist.get('class_2_count', 0))} ({class_dist.get('class_2_pct', 0.0):.2f}%)",
            "",
            "## 4. Linear vs RBF Performance",
            f"- Linear train/test F1-macro: {linear_train['f1_macro']:.4f} / {linear_test['f1_macro']:.4f}",
            f"- RBF train/test F1-macro: {rbf_train['f1_macro']:.4f} / {rbf_test['f1_macro']:.4f}",
            f"- Linear train-test F1 gap/status: {linear_gap:.4f} / {_overfit_status(linear_gap, config.overfit_gap_target)}",
            f"- RBF train-test F1 gap/status: {rbf_gap:.4f} / {_overfit_status(rbf_gap, config.overfit_gap_target)}",
            "",
            "## 5. ROC-AUC (OvR)",
            f"- Linear train/test ROC-AUC: {roc_auc['linear_train_ovr_macro']:.4f} / {roc_auc['linear_test_ovr_macro']:.4f}",
            f"- RBF train/test ROC-AUC: {roc_auc['rbf_train_ovr_macro']:.4f} / {roc_auc['rbf_test_ovr_macro']:.4f}",
            "",
            "## 6. Confidence Analysis (selected model)",
            f"- Avg confidence (correct): {confidence['avg_confidence_correct']:.4f}",
            f"- Avg confidence (incorrect): {confidence['avg_confidence_incorrect']:.4f}",
            f"- High-confidence errors (p>{confidence['confidence_threshold']:.2f}): {confidence['high_confidence_errors']}",
            "",
            "## 7. Linear SVM Interpretability",
            f"- Top-10 linear feature overlap with LR: {feature_cmp.get('svm_logreg_overlap_count', 0)}",
            f"- Top-10 linear feature overlap with XGB SHAP: {feature_cmp.get('svm_xgb_overlap_count', 0)}",
            f"- Top-10 linear feature overlap with LGBM SHAP: {feature_cmp.get('svm_lgbm_overlap_count', 0)}",
            "",
            "## 8. Spatial Ablation (selected model)",
            f"- With spatial accuracy/F1: {spatial['with_spatial_test_accuracy']:.4f} / {spatial['with_spatial_test_f1_macro']:.4f}",
            f"- Without spatial accuracy/F1: {spatial['without_spatial_test_accuracy']:.4f} / {spatial['without_spatial_test_f1_macro']:.4f}",
            f"- Spatial delta accuracy: {spatial['accuracy_difference']:.4f}",
            f"- Spatial delta F1: {spatial['f1_difference']:.4f}",
            "",
            "## 9. Final Conclusion",
            "- This SVM study adds a rigorously scaled non-tree benchmark and directly tests linear separability vs nonlinear gains.",
            "- Model choice follows scientific parsimony: choose linear unless nonlinear gains are materially higher.",
        ]
    )


def run_svm_research(config: SVMResearchConfig) -> dict:
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(config.train_path)
    test_df = pd.read_parquet(config.test_path)

    _validate(train_df, "final_train")
    _validate(test_df, "final_test")
    _check_feature_consistency(train_df, test_df)

    X_train = train_df[FEATURES].copy()
    y_train = train_df[TARGET].astype(int).copy()
    X_test = test_df[FEATURES].copy()
    y_test = test_df[TARGET].astype(int).copy()
    LOGGER.info("Train shape: %s | Test shape: %s", X_train.shape, X_test.shape)
    LOGGER.info("Features: %s", FEATURES)

    class_dist = _class_distribution(y_train)
    imbalance = _is_imbalanced(y_train)
    class_weight = "balanced" if imbalance else None
    LOGGER.info("Class distribution: %s", class_dist)
    LOGGER.info("Imbalance detected=%s | class_weight=%s", imbalance, class_weight)

    tuning = _fit_grid_search(
        X_train=X_train,
        y_train=y_train,
        class_weight=class_weight,
        random_state=config.random_state,
        cv_folds=config.cv_folds,
    )

    # Final scaling is train-only, then applied to test.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, config.outputs_dir / "svm_scaler.joblib")

    linear_model, linear_train_time = _train_final_model(
        kernel="linear",
        params=tuning["linear"]["best_params"],
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        class_weight=class_weight,
        random_state=config.random_state,
    )
    rbf_model, rbf_train_time = _train_final_model(
        kernel="rbf",
        params=tuning["rbf"]["best_params"],
        X_train_scaled=X_train_scaled,
        y_train=y_train,
        class_weight=class_weight,
        random_state=config.random_state,
    )
    LOGGER.info("Linear SVM training time: %.3f sec", linear_train_time)
    LOGGER.info("RBF SVM training time: %.3f sec", rbf_train_time)

    linear_train, linear_train_pred, linear_train_prob = _evaluate(
        linear_model, X_train_scaled, y_train, "train", config.outputs_dir, "svm_linear"
    )
    linear_test, linear_test_pred, linear_test_prob = _evaluate(
        linear_model, X_test_scaled, y_test, "test", config.outputs_dir, "svm_linear"
    )
    rbf_train, rbf_train_pred, rbf_train_prob = _evaluate(
        rbf_model, X_train_scaled, y_train, "train", config.outputs_dir, "svm_rbf"
    )
    rbf_test, rbf_test_pred, rbf_test_prob = _evaluate(
        rbf_model, X_test_scaled, y_test, "test", config.outputs_dir, "svm_rbf"
    )

    # Simplicity principle: prefer linear when performance is effectively similar.
    rbf_gain = rbf_test["f1_macro"] - linear_test["f1_macro"]
    if rbf_gain > config.simplicity_margin:
        selected_name = "rbf"
        selected_model = rbf_model
        selected_train = rbf_train
        selected_test = rbf_test
        selected_test_pred = rbf_test_pred
        selected_test_prob = rbf_test_prob
    else:
        selected_name = "linear"
        selected_model = linear_model
        selected_train = linear_train
        selected_test = linear_test
        selected_test_pred = linear_test_pred
        selected_test_prob = linear_test_prob

    # Save canonical confusion matrices from selected model by promoting
    # the already-rendered kernel-specific matrix files.
    for split_name in ["train", "test"]:
        shutil.copy2(
            config.outputs_dir / f"svm_{selected_name}_confusion_matrix_{split_name}.png",
            config.outputs_dir / f"svm_confusion_matrix_{split_name}.png",
        )

    roc_auc = {
        "linear_train_ovr_macro": _model_roc_auc(y_train, linear_train_prob),
        "linear_test_ovr_macro": _model_roc_auc(y_test, linear_test_prob),
        "rbf_train_ovr_macro": _model_roc_auc(y_train, rbf_train_prob),
        "rbf_test_ovr_macro": _model_roc_auc(y_test, rbf_test_prob),
        "selected_model": selected_name,
    }
    (config.outputs_dir / "svm_roc_auc.json").write_text(json.dumps(roc_auc, indent=2), encoding="utf-8")

    confidence = _confidence_analysis(y_test, selected_test_pred, selected_test_prob, config.confidence_threshold)
    confidence["selected_model"] = selected_name
    (config.outputs_dir / "svm_confidence_analysis.json").write_text(
        json.dumps(confidence, indent=2),
        encoding="utf-8",
    )

    linear_imp = _linear_importance(linear_model, FEATURES, config.outputs_dir)
    feature_cmp = _feature_consistency(config.outputs_dir, linear_imp)

    selected_gap = selected_train["f1_macro"] - selected_test["f1_macro"]
    overfit = {
        "selected_model": selected_name,
        "selected_train_minus_test_f1_gap": float(selected_gap),
        "target_gap": config.overfit_gap_target,
        "status": _overfit_status(selected_gap, config.overfit_gap_target),
        "linear_gap": float(linear_train["f1_macro"] - linear_test["f1_macro"]),
        "rbf_gap": float(rbf_train["f1_macro"] - rbf_test["f1_macro"]),
    }

    # Spatial ablation on selected model with train-only scaling.
    scaler_ns = StandardScaler()
    X_train_ns = scaler_ns.fit_transform(X_train[NON_SPATIAL_FEATURES])
    X_test_ns = scaler_ns.transform(X_test[NON_SPATIAL_FEATURES])
    spatial_model = SVC(
        kernel=selected_name,
        class_weight=class_weight,
        probability=True,
        random_state=config.random_state,
        **tuning[selected_name]["best_params"],
    )
    spatial_model.fit(X_train_ns, y_train)
    spatial_pred = spatial_model.predict(X_test_ns)
    spatial = {
        "selected_model": selected_name,
        "with_spatial_test_accuracy": float(selected_test["accuracy"]),
        "without_spatial_test_accuracy": float(accuracy_score(y_test, spatial_pred)),
        "with_spatial_test_f1_macro": float(selected_test["f1_macro"]),
        "without_spatial_test_f1_macro": float(f1_score(y_test, spatial_pred, average="macro", zero_division=0)),
    }
    spatial["accuracy_difference"] = spatial["with_spatial_test_accuracy"] - spatial["without_spatial_test_accuracy"]
    spatial["f1_difference"] = spatial["with_spatial_test_f1_macro"] - spatial["without_spatial_test_f1_macro"]
    (config.outputs_dir / "svm_spatial_comparison.json").write_text(json.dumps(spatial, indent=2), encoding="utf-8")

    cfg = asdict(config)
    for key, value in list(cfg.items()):
        if isinstance(value, Path):
            cfg[key] = str(value)

    metrics = {
        "config": cfg,
        "class_distribution_train": class_dist,
        "class_weight_used": class_weight,
        "tuning": tuning,
        "training_time_seconds": {"linear": linear_train_time, "rbf": rbf_train_time},
        "model_comparison": {
            "linear": {"train": linear_train, "test": linear_test},
            "rbf": {"train": rbf_train, "test": rbf_test},
            "rbf_minus_linear_test_f1": float(rbf_gain),
            "simplicity_margin": config.simplicity_margin,
            "selected_model": selected_name,
        },
        "roc_auc": roc_auc,
        "confidence_analysis": confidence,
        "overfitting": overfit,
        "feature_consistency": feature_cmp,
        "spatial_comparison": spatial,
    }
    (config.outputs_dir / "svm_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = _build_report(
        config=config,
        class_dist=class_dist,
        class_weight=class_weight,
        tuning=tuning,
        chosen_model=selected_name,
        linear_train=linear_train,
        linear_test=linear_test,
        rbf_train=rbf_train,
        rbf_test=rbf_test,
        roc_auc=roc_auc,
        confidence=confidence,
        feature_cmp=feature_cmp,
        spatial=spatial,
    )
    (config.outputs_dir / "svm_report.md").write_text(report, encoding="utf-8")

    LOGGER.info("SVM research pipeline completed. Selected model: %s", selected_name)
    return metrics
