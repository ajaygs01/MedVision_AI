"""
Evaluation script for 3D U-Net on held-out BraTS test cohort.
Computes Dice, IoU, Precision, and Recall for WT, TC, ET and per-class (NCR/NET, ED, ET).
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import torch
from torch.utils.data import DataLoader

from ml.brain_mri.config import (
    CHECKPOINT_BEST_PATH,
    DATASET_DIR,
    DEFAULT_PATCH_SIZE,
    IN_CHANNELS,
    NUM_CLASSES,
)
from ml.brain_mri.dataset import BraTSDataset, get_patient_splits, scan_brats_patients, verify_brats_dataset
from ml.brain_mri.losses import compute_binary_seg_metrics
from ml.brain_mri.model import UNet3D


def run_evaluation(
    checkpoint_path: Path = CHECKPOINT_BEST_PATH,
    test_patients: Optional[List[Dict[str, Any]]] = None,
    data_dir: Path = DATASET_DIR,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Evaluates trained 3D U-Net checkpoint on held-out test split.
    Computes WT, TC, ET, Mean Dice, IoU, Precision, Recall, and per-class metrics.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not checkpoint_path.exists():
        return {
            "status": "not_trained",
            "message": f"No model checkpoint found at {checkpoint_path.resolve()}.",
            "metrics": {},
        }

    if test_patients is None:
        data_info = verify_brats_dataset(data_dir)
        if data_info["status"] == "dataset_missing":
            return {
                "status": "dataset_missing",
                "message": data_info["message"],
                "metrics": {},
            }
        patients = scan_brats_patients(data_dir)
        complete = [p for p in patients if p.get("is_complete")]
        if not complete:
            return {
                "status": "no_test_data",
                "message": "No complete patient studies available in dataset directory.",
                "metrics": {},
            }
        _, _, test_patients = get_patient_splits(complete)

    if not test_patients:
        return {
            "status": "empty_test_split",
            "message": "Held-out test split contains 0 studies.",
            "metrics": {},
        }

    ckpt = torch.load(checkpoint_path, map_location=device)
    base_filters = ckpt.get("config", {}).get("base_filters", 16)
    patch_size = tuple(ckpt.get("config", {}).get("patch_size", DEFAULT_PATCH_SIZE))
    model = UNet3D(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES, base_filters=base_filters).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_dataset = BraTSDataset(test_patients, patch_size=patch_size, is_training=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    subregion_acc: Dict[str, List[Dict[str, float]]] = {"WT": [], "TC": [], "ET": []}
    class_acc: Dict[str, List[Dict[str, float]]] = {"NCR_NET": [], "ED": [], "ET": []}

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader, start=1):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)

            for i in range(preds.shape[0]):
                p, t = preds[i], masks[i]
                subregion_acc["WT"].append(compute_binary_seg_metrics(p >= 1, t >= 1))
                subregion_acc["TC"].append(compute_binary_seg_metrics((p == 1) | (p == 3), (t == 1) | (t == 3)))
                subregion_acc["ET"].append(compute_binary_seg_metrics(p == 3, t == 3))
                class_acc["NCR_NET"].append(compute_binary_seg_metrics(p == 1, t == 1))
                class_acc["ED"].append(compute_binary_seg_metrics(p == 2, t == 2))
                class_acc["ET"].append(compute_binary_seg_metrics(p == 3, t == 3))
            if batch_idx % 8 == 0 or batch_idx == len(test_loader):
                print(f"  [Test Eval] {batch_idx}/{len(test_loader)} studies evaluated", flush=True)

    def _avg(items: List[Dict[str, float]]) -> Dict[str, float]:
        n = max(1, len(items))
        return {k: round(sum(d[k] for d in items) / n, 4) for k in ("dice", "iou", "precision", "recall")}

    wt = _avg(subregion_acc["WT"])
    tc = _avg(subregion_acc["TC"])
    et = _avg(subregion_acc["ET"])
    mean_dice = round((wt["dice"] + tc["dice"] + et["dice"]) / 3.0, 4)
    mean_iou = round((wt["iou"] + tc["iou"] + et["iou"]) / 3.0, 4)
    mean_precision = round((wt["precision"] + tc["precision"] + et["precision"]) / 3.0, 4)
    mean_recall = round((wt["recall"] + tc["recall"] + et["recall"]) / 3.0, 4)

    results = {
        "status": "success",
        "evaluated_studies": len(test_patients),
        "metrics": {
            "whole_tumor_dice": wt["dice"],
            "tumor_core_dice": tc["dice"],
            "enhancing_tumor_dice": et["dice"],
            "mean_dice": mean_dice,
            "mean_iou": mean_iou,
            "mean_precision": mean_precision,
            "mean_recall": mean_recall,
        },
        "subregion_metrics": {
            "WT": wt,
            "TC": tc,
            "ET": et,
        },
        "per_class_metrics": {
            "NCR_NET_label_1": _avg(class_acc["NCR_NET"]),
            "ED_label_2": _avg(class_acc["ED"]),
            "ET_label_3": _avg(class_acc["ET"]),
        },
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate 3D U-Net on held-out BraTS test cohort")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINT_BEST_PATH), help="Path to checkpoint .pth")
    parser.add_argument("--data-dir", type=str, default=str(DATASET_DIR), help="Path to BraTS dataset directory")
    args = parser.parse_args()

    res = run_evaluation(checkpoint_path=Path(args.checkpoint), data_dir=Path(args.data_dir))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
