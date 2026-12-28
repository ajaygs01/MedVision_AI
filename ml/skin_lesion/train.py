import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Ensure repository root is on sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.skin_lesion.config import SkinLesionConfig, HAM10000_CLASSES
from ml.skin_lesion.model import build_skin_lesion_model
from ml.skin_lesion.dataset import (
    validate_dataset_presence,
    split_lesions_zero_leakage,
    get_skin_transforms,
    HAM10000Dataset,
)
from ml.skin_lesion.evaluate import evaluate_model, save_metrics


def _compute_class_weights(train_df: pd.DataFrame, num_classes: int, device: str) -> torch.Tensor:
    """Computes dampened inverse-frequency class weights to counter HAM10000 imbalance."""
    from ml.skin_lesion.config import CLASS_TO_IDX

    counts = np.zeros(num_classes, dtype=np.float32)
    for label in train_df["dx"].astype(str):
        idx = CLASS_TO_IDX.get(label, -1)
        if 0 <= idx < num_classes:
            counts[idx] += 1.0
    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    # Dampened square-root inverse frequency prevents minority-class gradient explosion
    weights = np.sqrt(total / (num_classes * counts))
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _save_confusion_matrix_plot(cm: list, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        arr = np.array(cm, dtype=float)
        row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
        norm = arr / row_sums

        fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=140)
        im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ticks = np.arange(len(HAM10000_CLASSES))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(HAM10000_CLASSES, rotation=30, ha="right")
        ax.set_yticklabels(HAM10000_CLASSES)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title("Skin Lesion Validation Confusion Matrix (Row-Normalized)")
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                color = "white" if norm[i, j] > 0.5 else "#1A1512"
                ax.text(j, i, f"{int(arr[i, j])}", ha="center", va="center", color=color, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
    except Exception as exc:
        print(f"[MediVision-AI] Warning: could not save confusion matrix plot: {exc}", flush=True)


def train_skin_lesion_model(
    config: Optional[SkinLesionConfig] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    pretrained: bool = False,
    resume: bool = False,
    use_class_weights: bool = True,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
) -> Dict[str, Any]:
    """
    Executes resource-safe, resumable CPU training for Skin Lesion Analysis
    with optional class-weighted CrossEntropyLoss to mitigate HAM10000 class imbalance.
    """
    cfg = config or SkinLesionConfig()
    epochs = epochs or cfg.epochs
    batch_size = batch_size or cfg.batch_size
    lr = lr or cfg.lr
    device = cfg.device

    print(f"[MediVision-AI] Initializing Skin Lesion training pipeline on {device.upper()}...", flush=True)
    print(f"[MediVision-AI] Target artifacts directory: {cfg.artifacts_dir}", flush=True)

    # 1. Dataset verification
    status = validate_dataset_presence(cfg)
    if not status["available"]:
        print(f"[MediVision-AI] Error: {status['message']}", flush=True)
        return {
            "status": "dataset_missing",
            "message": status["message"],
        }

    # 2. Ingest metadata and perform zero-leakage split
    meta_df = pd.read_csv(cfg.get_metadata_path())
    print(f"[MediVision-AI] Ingested {len(meta_df)} metadata rows across {meta_df['lesion_id'].nunique()} unique lesions.", flush=True)

    train_df, val_df = split_lesions_zero_leakage(meta_df, val_ratio=0.2, seed=42)
    if max_train_samples > 0 and max_train_samples < len(train_df):
        train_df = train_df.sample(n=max_train_samples, random_state=42).reset_index(drop=True)
    if max_val_samples > 0 and max_val_samples < len(val_df):
        val_df = val_df.sample(n=max_val_samples, random_state=42).reset_index(drop=True)
    print(f"[MediVision-AI] Patient-level split: {len(train_df)} train images, {len(val_df)} val images (0% lesion leakage).", flush=True)

    train_dataset = HAM10000Dataset(train_df, cfg.get_image_dirs(), transform=get_skin_transforms(cfg.image_size, is_train=True))
    val_dataset = HAM10000Dataset(val_df, cfg.get_image_dirs(), transform=get_skin_transforms(cfg.image_size, is_train=False))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=cfg.num_workers)

    # 3. Model setup
    model = build_skin_lesion_model(num_classes=cfg.num_classes, pretrained=pretrained)
    model.to(device)

    if use_class_weights:
        cls_weights = _compute_class_weights(train_df, cfg.num_classes, device)
        print(f"[MediVision-AI] Using dampened inverse-frequency class weights: {[round(float(w), 3) for w in cls_weights]}", flush=True)
        criterion = nn.CrossEntropyLoss(weight=cls_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = cfg.artifacts_dir / "last_checkpoint.pth"
    best_ckpt_path = cfg.get_checkpoint_path()
    metrics_path = cfg.get_metrics_path()

    start_epoch = 1
    best_val_bal_acc = -1.0
    best_val_loss = float("inf")
    best_metrics = None
    history = []

    if resume and (last_ckpt_path.exists() or best_ckpt_path.exists()):
        resume_path = last_ckpt_path if last_ckpt_path.exists() else best_ckpt_path
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as exc:
                print(f"[MediVision-AI] Optimizer state skipped on resume: {exc}", flush=True)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("val_loss", float("inf")))
        best_val_bal_acc = float(ckpt.get("best_val_bal_acc", -1.0))
        if metrics_path.exists():
            try:
                with open(metrics_path, "r", encoding="utf-8") as f:
                    prev_metrics = json.load(f)
                history = list(prev_metrics.get("history", []))
                if best_val_bal_acc < 0:
                    best_val_bal_acc = float(prev_metrics.get("balanced_accuracy", -1.0))
                if best_metrics is None:
                    best_metrics = prev_metrics
            except Exception:
                pass
        print(
            f"[MediVision-AI] Resumed from {resume_path.name} at epoch {start_epoch} "
            f"(prior best balanced_acc={best_val_bal_acc:.4f}, preserved {len(history)} history rows).",
            flush=True,
        )

    print(f"[MediVision-AI] Starting training: epochs {start_epoch}..{epochs}, batch_size={batch_size}, lr={lr}...", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

            if (batch_idx + 1) % 500 == 0 or (batch_idx + 1) == len(train_loader):
                step_loss = running_loss / max(total, 1)
                step_acc = correct / max(total, 1)
                print(f"  [Epoch {epoch:02d}/{epochs:02d}] Step [{batch_idx+1:04d}/{len(train_loader):04d}] Loss: {step_loss:.4f} Acc: {step_acc:.4f}", flush=True)

        epoch_train_loss = running_loss / max(total, 1)
        epoch_train_acc = correct / max(total, 1)

        # Validation evaluation
        val_eval = evaluate_model(model, val_loader, criterion, device=device)
        val_loss = val_eval["val_loss"]
        val_acc = val_eval["accuracy"]
        val_bal_acc = val_eval["balanced_accuracy"]

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} BalAcc: {val_bal_acc:.4f}",
            flush=True,
        )

        history.append({
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "train_acc": epoch_train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_balanced_acc": val_bal_acc,
            "class_weighted": use_class_weights,
        })

        # Select best checkpoint by balanced accuracy (critical for imbalanced dermatology data)
        is_better = (val_bal_acc > best_val_bal_acc) or (
            abs(val_bal_acc - best_val_bal_acc) < 1e-6 and val_loss < best_val_loss
        )
        if is_better:
            best_val_bal_acc = val_bal_acc
            best_val_loss = val_loss
            best_metrics = val_eval
            best_metrics["epoch"] = epoch
            best_metrics["history"] = history
            best_metrics["model_architecture"] = "EfficientNet-B0"
            best_metrics["class_weighted"] = use_class_weights
            best_metrics["checkpoint_path"] = str(best_ckpt_path)

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "best_val_bal_acc": best_val_bal_acc,
                "num_classes": cfg.num_classes,
                "classes": HAM10000_CLASSES,
            }, best_ckpt_path)

            save_metrics(best_metrics, metrics_path)
            _save_confusion_matrix_plot(val_eval["confusion_matrix"], cfg.artifacts_dir / "confusion_matrix.png")
            print(f"  --> Saved new best checkpoint (BalAcc={best_val_bal_acc:.4f}) to {best_ckpt_path}", flush=True)

        # Save last checkpoint for safe resume
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "best_val_bal_acc": best_val_bal_acc,
        }, last_ckpt_path)

    print("[MediVision-AI] Training complete.", flush=True)
    return {
        "status": "success",
        "best_val_loss": best_val_loss,
        "best_val_balanced_acc": best_val_bal_acc,
        "checkpoint_path": str(best_ckpt_path),
        "metrics_path": str(metrics_path),
        "metrics": best_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="MediVision-AI Skin Lesion Training CLI")
    parser.add_argument("--verify-only", action="store_true", help="Only verify dataset availability and structure")
    parser.add_argument("--epochs", type=int, default=5, help="Target total training epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--pretrained", action="store_true", help="Initialize from pretrained ImageNet weights")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable inverse-frequency class weights")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional cap on training samples (0=all)")
    parser.add_argument("--max-val-samples", type=int, default=0, help="Optional cap on val samples (0=all)")
    args = parser.parse_args()

    cfg = SkinLesionConfig()
    if args.verify_only:
        res = validate_dataset_presence(cfg)
        print(f"[Dataset Verification] Available: {res['available']}")
        print(f"[Dataset Verification] Message: {res['message']}")
        sys.exit(0 if res["available"] else 1)

    result = train_skin_lesion_model(
        config=cfg,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=args.pretrained,
        resume=args.resume,
        use_class_weights=not args.no_class_weights,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )
    if result.get("status") != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
