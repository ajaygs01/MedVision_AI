"""
Centralized Model Evaluation API.
Reads strictly real, persisted metrics.json files and evaluation plot artifacts from disk.
Never fabricates metrics or scores.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

router = APIRouter(prefix="/evaluation", tags=["Model Evaluation & Benchmarks"])

_BACKEND_DIR = Path(__file__).resolve().parents[3]
_PROJECT_ROOT = _BACKEND_DIR.parent

METRIC_SOURCES = {
    "chest_xray": [
        _BACKEND_DIR / "model_artifacts" / "chest_xray" / "metrics.json",
        _PROJECT_ROOT / "model_artifacts" / "chest_xray_cnn" / "metrics.json",
    ],
    "brain_mri": [
        _BACKEND_DIR / "model_artifacts" / "brain_mri" / "metrics.json",
        _BACKEND_DIR / "model_artifacts" / "brain_mri" / "custom_10p_3e" / "metrics.json",
    ],
    "skin_lesion": [
        _BACKEND_DIR / "model_artifacts" / "skin_lesion" / "metrics.json",
    ],
    "yolo_detection": [
        _BACKEND_DIR / "model_artifacts" / "yolo_detection" / "metrics.json",
    ],
    "clinical_ml": [
        _BACKEND_DIR / "model_artifacts" / "clinical_ml" / "metrics.json",
        _PROJECT_ROOT / "model_artifacts" / "clinical_ml" / "metrics.json",
    ],
}

PLOT_WHITELIST = {
    "clinical_ml_cm": _BACKEND_DIR / "model_artifacts" / "clinical_ml" / "confusion_matrix.png",
    "clinical_ml_roc": _BACKEND_DIR / "model_artifacts" / "clinical_ml" / "roc_curve.png",
    "chest_xray_cm": _BACKEND_DIR / "model_artifacts" / "chest_xray" / "confusion_matrix.png",
    "chest_xray_roc": _BACKEND_DIR / "model_artifacts" / "chest_xray" / "roc_curve.png",
    "skin_lesion_cm": _BACKEND_DIR / "model_artifacts" / "skin_lesion" / "confusion_matrix.png",
    "yolo_results": _BACKEND_DIR / "model_artifacts" / "yolo_detection" / "runs" / "rsna_cpu_exp3" / "results.png",
    "yolo_cm": _BACKEND_DIR / "model_artifacts" / "yolo_detection" / "runs" / "rsna_cpu_exp3" / "confusion_matrix_normalized.png",
    "yolo_pr": _BACKEND_DIR / "model_artifacts" / "yolo_detection" / "runs" / "rsna_cpu_exp3" / "BoxPR_curve.png",
    "yolo_test_preview": _PROJECT_ROOT / "runs" / "detect" / "backend" / "model_artifacts" / "yolo_detection" / "test_eval" / "val_batch0_pred.jpg",
}


def _load_first_existing(candidates: list[Path]) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
    for path in candidates:
        if path.exists() and path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f), str(path)
            except Exception:
                continue
    return None, None


@router.get("/summary", status_code=status.HTTP_200_OK, summary="Get Real Metrics Across All Models")
async def get_evaluation_summary():
    modules: Dict[str, Any] = {}
    for key, paths in METRIC_SOURCES.items():
        payload, src = _load_first_existing(paths)
        modules[key] = {
            "available": payload is not None,
            "source_file": src,
            "data": payload,
        }

    available_plots = {
        plot_key: f"/api/evaluation/plots/{plot_key}"
        for plot_key, p in PLOT_WHITELIST.items()
        if p.exists() and p.is_file()
    }

    return {
        "status": "success",
        "modules": modules,
        "available_plots": available_plots,
        "disclaimer": (
            "All metrics are loaded directly from persisted model evaluation JSON artifacts. "
            "Academic research prototypes only; not clinically validated."
        ),
    }


@router.get("/plots/{plot_key}", summary="Serve Evaluation Plot Image")
async def get_evaluation_plot(plot_key: str):
    path = PLOT_WHITELIST.get(plot_key)
    if path is None or not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Plot '{plot_key}' not available.")
    media_type = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return FileResponse(path, media_type=media_type)
