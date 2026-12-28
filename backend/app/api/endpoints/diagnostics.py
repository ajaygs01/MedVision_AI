"""
System Diagnostics & Runtime Telemetry API.
Provides live read-only status for Settings & Diagnostics UI (never exposes secrets/credentials).
"""

import importlib.util
import platform
import shutil
import sys
from pathlib import Path
from typing import Dict

from fastapi import APIRouter, Depends

from app.core.auth_deps import require_roles
from app.core.config import get_settings
from app.db.mongodb import check_mongo_connection, get_active_mongo_engine

router = APIRouter(prefix="/system", tags=["System Diagnostics"])

_BACKEND_DIR = Path(__file__).resolve().parents[3]
_PROJECT_ROOT = _BACKEND_DIR.parent


def _artifact_info(path: Path) -> Dict:
    if path.exists() and path.is_file():
        return {
            "exists": True,
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "filename": path.name,
        }
    return {"exists": False, "size_mb": 0.0, "filename": path.name}


@router.get(
    "/diagnostics",
    summary="Get Live Platform Diagnostics (ADMIN Only, No Secrets Exposed)",
    dependencies=[Depends(require_roles("ADMIN"))],
)
async def get_system_diagnostics():
    settings = get_settings()
    db_ok, db_details = await check_mongo_connection()

    disk = shutil.disk_usage(str(_PROJECT_ROOT))
    free_gb = round(disk.free / (1024**3), 2)
    total_gb = round(disk.total / (1024**3), 2)

    cuda_available = False
    torch_version = None
    try:
        import torch
        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
    except Exception:
        pass

    optional_packages = [
        "torch",
        "torchvision",
        "ultralytics",
        "nibabel",
        "pydicom",
        "sklearn",
        "matplotlib",
        "reportlab",
        "motor",
        "pymongo",
        "xgboost",
        "shap",
        "captum",
        "pypdf",
        "faiss",
    ]
    package_status = {pkg: bool(importlib.util.find_spec(pkg)) for pkg in optional_packages}

    artifacts = {
        "chest_xray_resnet50": _artifact_info(_BACKEND_DIR / "model_artifacts" / "chest_xray" / "resnet50_best.pth"),
        "brain_mri_production": _artifact_info(_BACKEND_DIR / "model_artifacts" / "brain_mri" / "unet3d_best.pth"),
        "brain_mri_experimental": _artifact_info(
            _BACKEND_DIR / "model_artifacts" / "brain_mri" / "custom_10p_3e" / "unet3d_best.pth"
        ),
        "skin_lesion_efficientnet": _artifact_info(
            _BACKEND_DIR / "model_artifacts" / "skin_lesion" / "efficientnet_best.pth"
        ),
        "yolo_yolov8n": _artifact_info(_BACKEND_DIR / "model_artifacts" / "yolo_detection" / "yolov8_best.pt"),
        "clinical_ml_model": _artifact_info(
            _BACKEND_DIR / "model_artifacts" / "clinical_ml" / "random_forest_risk_model.joblib"
        ),
    }

    return {
        "project_name": settings.project_name,
        "version": settings.version,
        "environment": settings.environment,
        "api_prefix": settings.api_v1_prefix,
        "runtime": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_version": torch_version,
            "cuda_available": cuda_available,
            "device": "cuda" if cuda_available else "cpu",
            "disk_free_gb": free_gb,
            "disk_total_gb": total_gb,
        },
        "database": {
            "connected": db_ok,
            "engine": get_active_mongo_engine(),
            "details": db_details,
            "db_name": settings.mongodb_db_name,
            "uri_configured": bool(settings.mongodb_uri and settings.mongodb_uri.strip()),
        },
        "brain_mri_experimental_mode": settings.brain_mri_experimental_mode,
        "packages": package_status,
        "artifacts": artifacts,
    }
