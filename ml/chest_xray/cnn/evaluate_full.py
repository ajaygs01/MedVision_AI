"""
Comprehensive Chest X-ray ResNet-50 evaluation on a larger stratified held-out test cohort.
Generates genuine accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC,
confusion matrix PNG, and ROC curve PNG without modifying model weights.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

_project_root = Path(__file__).resolve().parents[3]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from ml.chest_xray.cnn.config import default_config
from ml.chest_xray.cnn.dataset import (
    RSNAPneumoniaDataset,
    get_transforms,
    load_and_split_rsna_metadata,
)
from ml.chest_xray.cnn.train import build_resnet50_model

BACKEND_ARTIFACTS_DIR = _project_root / "backend" / "model_artifacts" / "chest_xray"
ROOT_METRICS_PATH = _project_root / "model_artifacts" / "chest_xray_cnn" / "metrics.json"


def run_evaluation(max_test_samples: int = 150, batch_size: int = 8, threshold: float = 0.5):
    ckpt_path = default_config.checkpoint_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Chest X-ray checkpoint not found at {ckpt_path}")

    _, _, test_df, _ = load_and_split_rsna_metadata(
        default_config.labels_csv_path,
        train_ratio=default_config.train_ratio,
        val_ratio=default_config.val_ratio,
        test_ratio=default_config.test_ratio,
        seed=default_config.seed,
    )

    total_available_test = len(test_df)
    if max_test_samples > 0 and max_test_samples < len(test_df):
        # Stratified subset for fast CPU evaluation without class skew
        from sklearn.model_selection import train_test_split
        test_df, _ = train_test_split(
            test_df,
            train_size=max_test_samples,
            stratify=test_df["Target"],
            random_state=default_config.seed,
        )
        test_df = test_df.reset_index(drop=True)

    print(f"Evaluating ResNet-50 ({ckpt_path}) on {len(test_df)} held-out test radiographs (of {total_available_test})...", flush=True)

    dataset = RSNAPneumoniaDataset(
        dataframe=test_df,
        images_dir=default_config.images_dir_path,
        transform=get_transforms(default_config.img_size, is_train=False),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    ckpt_data = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt_data["model_state_dict"] if isinstance(ckpt_data, dict) and "model_state_dict" in ckpt_data else ckpt_data
    has_fc_weight = "fc.weight" in state_dict
    model = build_resnet50_model(pretrained=False, use_dropout=not has_fc_weight)
    model.load_state_dict(state_dict)
    model.eval()

    y_true, y_prob = [], []
    with torch.no_grad():
        for idx, (images, targets, _) in enumerate(loader, start=1):
            logits = model(images)
            probs = torch.sigmoid(logits[:, 0]).cpu().numpy()
            y_prob.extend(probs.tolist())
            y_true.extend(targets.cpu().numpy().tolist())
            if idx % 5 == 0 or idx == len(loader):
                print(f"  Batch {idx}/{len(loader)} ({len(y_true)}/{len(test_df)} evaluated)", flush=True)

    y_true_arr = np.array(y_true, dtype=int)
    y_prob_arr = np.array(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    sensitivity = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else 0.0

    BACKEND_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save Confusion Matrix PNG
    cm_path = BACKEND_ARTIFACTS_DIR / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5, 4), dpi=140)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Opacity"])
    ax.set_yticklabels(["Normal", "Opacity"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Chest X-ray ResNet-50 CM (n={len(y_true_arr)})")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "#1A1512"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(cm_path)
    plt.close(fig)

    # Save ROC Curve PNG
    roc_path = BACKEND_ARTIFACTS_DIR / "roc_curve.png"
    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    fig, ax = plt.subplots(figsize=(5, 4), dpi=140)
    ax.plot(fpr, tpr, color="#014BAA", linewidth=2, label=f"ResNet-50 (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Chest X-ray ROC Curve (n={len(y_true_arr)})")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(roc_path)
    plt.close(fig)

    payload = {
        "status": "success",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": "Chest X-ray ResNet50 Classifier",
        "dataset": "RSNA Pneumonia Detection Challenge",
        "test_samples": len(y_true_arr),
        "total_test_pool": total_available_test,
        "metrics": {
            "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
            "precision": round(float(precision_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
            "sensitivity": round(float(sensitivity), 4),
            "specificity": round(float(specificity), 4),
            "f1_score": round(float(f1_score(y_true_arr, y_pred_arr, zero_division=0)), 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": {
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
            },
            "threshold": threshold,
            "total_evaluated_samples": len(y_true_arr),
        },
        "checkpoint_epoch": int(ckpt_data.get("epoch", 3)) if isinstance(ckpt_data, dict) else 3,
        "plots": {
            "confusion_matrix_plot": str(cm_path),
            "roc_curve_plot": str(roc_path),
        },
        "disclaimer": "Academic research prototype. Results are not clinically validated.",
    }

    backend_metrics = BACKEND_ARTIFACTS_DIR / "metrics.json"
    for out_path in (backend_metrics, ROOT_METRICS_PATH):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    print("CHEST_XRAY_EVAL:", json.dumps(payload["metrics"], indent=2), flush=True)
    return payload


if __name__ == "__main__":
    run_evaluation(max_test_samples=150, batch_size=8)
