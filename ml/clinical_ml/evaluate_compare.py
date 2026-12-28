"""
Comprehensive Clinical ML multi-model cross-validation comparison and evaluation.
Strictly prevents leakage:
- Preprocessing fits inside each CV fold via sklearn Pipeline.
- Model selection uses 5-fold CV ROC-AUC + Validation ROC-AUC ONLY.
- Held-out test split is evaluated ONCE on the selected winning model.
Generates confusion matrix and ROC curve plots and saves real JSON metrics.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from ml.clinical_ml.config import (
    MODEL_ARTIFACTS_DIR,
    MODEL_PARAMS,
    MODEL_SAVE_PATH,
    RANDOM_SEED,
)
from ml.clinical_ml.dataset import build_preprocessor, get_train_val_test_data

ROOT_METRICS_PATH = _project_root / "model_artifacts" / "clinical_ml" / "metrics.json"
BACKEND_METRICS_PATH = Path(MODEL_ARTIFACTS_DIR) / "metrics.json"


def _candidate_models() -> Dict[str, Any]:
    return {
        "RandomForest": RandomForestClassifier(**MODEL_PARAMS),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=6,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_SEED,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.05,
            max_depth=4,
            random_state=RANDOM_SEED,
        ),
        "LogisticRegression": LogisticRegression(
            C=0.5,
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
    }


def _save_plots(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, model_name: str, out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    # Confusion Matrix
    cm_path = out_dir / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5, 4), dpi=140)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Disease", "Disease"])
    ax.set_yticklabels(["No Disease", "Disease"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Clinical ML Confusion Matrix ({model_name})")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "#1A1512"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)

    # ROC Curve
    roc_path = out_dir / "roc_curve.png"
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=140)
    ax.plot(fpr, tpr, color="#014BAA", linewidth=2, label=f"{model_name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Clinical ML Held-Out Test ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(roc_path)
    plt.close(fig)

    return {
        "confusion_matrix_plot": str(cm_path),
        "roc_curve_plot": str(roc_path),
    }


def _extract_feature_importances(pipeline: Pipeline, feature_cols: list) -> list:
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    try:
        cat_names = list(pre.named_transformers_["cat"]["encoder"].get_feature_names_out(feature_cols[5:]))
    except Exception:
        cat_names = []
    encoded_names = list(feature_cols[:5]) + cat_names

    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_[0], dtype=float))
        if importances.sum() > 0:
            importances = importances / importances.sum()
    else:
        return []

    pairs = sorted(
        zip(encoded_names, importances),
        key=lambda x: x[1],
        reverse=True,
    )
    return [{"feature": name, "importance": round(float(val), 4)} for name, val in pairs[:12]]


def run_comparison(promote_best: bool = True) -> Dict[str, Any]:
    data = get_train_val_test_data()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    feature_cols = data["feature_cols"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    candidates = _candidate_models()
    comparison = {}
    fitted_pipelines = {}

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")

        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)

        val_metrics = {
            "accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_val, val_prob)), 4),
            "f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_val, val_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_val, val_pred, zero_division=0)), 4),
        }

        # Selection score uses CV ROC-AUC primarily, with Val ROC-AUC as stability term (NO test data!)
        selection_score = round(float(0.65 * cv_auc.mean() + 0.35 * val_metrics["roc_auc"]), 4)

        comparison[name] = {
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "cv_accuracy_mean": round(float(cv_acc.mean()), 4),
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "val_metrics": val_metrics,
            "selection_score": selection_score,
        }
        fitted_pipelines[name] = pipe
        print(
            f"[{name}] CV AUC: {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f}) | "
            f"Val AUC: {val_metrics['roc_auc']:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Selection Score: {selection_score:.4f}"
        )

    best_name = max(comparison, key=lambda k: comparison[k]["selection_score"])
    best_pipe = fitted_pipelines[best_name]
    print(f"\nSelected best model (strictly via CV + Val, untouched test): {best_name}")

    # Evaluate selected model ONCE on held-out test set
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    specificity = tn / max(1, (tn + fp))
    sensitivity = tp / max(1, (tp + fn))

    top_features = _extract_feature_importances(best_pipe, feature_cols)
    out_dir = Path(MODEL_ARTIFACTS_DIR)
    plot_paths = _save_plots(y_test, test_pred, test_prob, best_name, out_dir)

    metrics_payload = {
        "model_name": f"Clinical Tabular Risk Predictor ({best_name})",
        "selected_model_key": best_name,
        "dataset": "UCI Cleveland Clinic Heart Disease Cohort",
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, test_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, test_prob)), 4),
            "f1": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
            "sensitivity_recall": round(float(sensitivity), 4),
            "specificity": round(float(specificity), 4),
            "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        },
        "confusion_matrix": {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        },
        "cv_comparison": comparison,
        "top_features": top_features,
        "plots": plot_paths,
        "disclaimer": "Academic research prototype. Must not be used as standalone clinical medical advice.",
    }

    # Preserve existing RandomForest checkpoint backup if promoting a different winner
    if promote_best:
        out_dir.mkdir(parents=True, exist_ok=True)
        pre = best_pipe.named_steps["preprocessor"]
        try:
            cat_names = list(pre.named_transformers_["cat"]["encoder"].get_feature_names_out(feature_cols[5:]))
        except Exception:
            cat_names = []
        encoded_names = list(feature_cols[:5]) + cat_names

        bundle = {
            "pipeline": best_pipe,
            "feature_cols": feature_cols,
            "encoded_feature_names": encoded_names,
            "val_metrics": comparison[best_name]["val_metrics"],
            "cv_metrics": {
                "mean_roc_auc": comparison[best_name]["cv_roc_auc_mean"],
                "std_roc_auc": comparison[best_name]["cv_roc_auc_std"],
                "mean_accuracy": comparison[best_name]["cv_accuracy_mean"],
            },
            "model_type": best_name,
            "dataset_name": "UCI Cleveland Heart Disease Cohort",
        }
        # Save comparison winner and keep original RF backup untouched
        backup_path = out_dir / "random_forest_risk_model_backup.joblib"
        if Path(MODEL_SAVE_PATH).exists() and not backup_path.exists():
            import shutil
            shutil.copy2(MODEL_SAVE_PATH, backup_path)
        joblib.dump(bundle, MODEL_SAVE_PATH)

    for path in (BACKEND_METRICS_PATH, ROOT_METRICS_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

    print(f"\nHeld-Out Test Metrics ({best_name}): {json.dumps(metrics_payload['metrics'], indent=2)}")
    print(f"Saved metrics to: {BACKEND_METRICS_PATH} and {ROOT_METRICS_PATH}")
    return metrics_payload


if __name__ == "__main__":
    run_comparison(promote_best=True)
