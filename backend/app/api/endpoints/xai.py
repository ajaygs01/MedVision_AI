import logging
from typing import List, Optional
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from app.schemas.clinical_ml import ClinicalPatientInput
from app.services.xai import xai_service

logger = logging.getLogger("medivision.api.xai")
router = APIRouter(prefix="/xai", tags=["Explainable AI (XAI)"])


class GradCAMResponse(BaseModel):
    id: Optional[str] = Field(default=None, description="Persisted analysis record ID in MongoDB")
    status: str = Field(description="'success', 'not_trained', or 'error'")
    attribution_method: str = Field(default="Grad-CAM (Gradient-Weighted Class Activation Mapping)")
    target_layer: str = Field(description="Convolutional feature layer tapped for gradients")
    prediction: Optional[str] = Field(default=None, description="Class label evaluated")
    confidence: Optional[float] = Field(default=None, description="Model prediction probability")
    threshold: float = Field(default=0.5, description="Decision threshold")
    filename: str = Field(description="Uploaded image filename")
    original_preview: Optional[str] = Field(default=None, description="Base64 data URL of original image")
    overlay_preview: Optional[str] = Field(default=None, description="Base64 data URL of heatmap overlay")
    heatmap_preview: Optional[str] = Field(default=None, description="Base64 data URL of standalone saliency heatmap")
    explanation: Optional[str] = Field(default=None, description="Interpretation of gradient concentration")
    disclaimer: str = Field(
        default="Explainable AI visual saliency maps are research visualizations and do not constitute an anatomical diagnosis."
    )
    message: Optional[str] = Field(default=None)


class XAIStatusResponse(BaseModel):
    engine: str = "Explainable AI (XAI) Attribution Suite"
    gradcam_ready: bool
    target_architecture: str = "ResNet-50 / EfficientNet-B0 / Clinical ML Pipeline"
    supported_methods: List[str] = Field(default_factory=list)
    disclaimer: str = "Research prototype for model transparency and interpretability."


@router.get(
    "/status",
    response_model=XAIStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Explainable AI Engine Status",
)
async def get_xai_status():
    return XAIStatusResponse(
        gradcam_ready=xai_service.is_ready(),
        supported_methods=xai_service.get_supported_methods(),
    )


@router.post(
    "/gradcam",
    response_model=GradCAMResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Grad-CAM Saliency Map for Chest Radiograph",
)
async def generate_gradcam_endpoint(
    file: UploadFile = File(..., description="Chest X-ray image file (.png, .jpg, .jpeg, .dcm)")
):
    if not file or not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No radiograph file was provided.")

    try:
        file_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Unable to read file: {exc}")

    result = xai_service.generate_chest_xray_gradcam(file_bytes, file.filename)
    if result.get("status") == "error":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result.get("message", "Grad-CAM failed."))

    if result.get("status") == "success":
        try:
            from app.db.mongodb import save_prediction_record
            record = {
                "modality": "chest_xray",
                "model_name": "Chest X-ray ResNet50 Classifier (Grad-CAM XAI)",
                "filename": file.filename,
                "file_type": "standard_image",
                "prediction": result.get("prediction"),
                "confidence": result.get("confidence"),
                "threshold": 0.5,
                "status": "success",
                "disclaimer": result.get("disclaimer"),
                "image_preview": result.get("original_preview"),
                "gradcam_preview": result.get("overlay_preview"),
                "heatmap_preview": result.get("heatmap_preview"),
            }
            inserted_id = await save_prediction_record(record)
            if inserted_id:
                result["id"] = inserted_id
        except Exception as exc:
            logger.warning(f"Could not persist Grad-CAM history: {exc}")

    return GradCAMResponse(**result)


@router.post(
    "/integrated-gradients",
    response_model=GradCAMResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Integrated Gradients Attribution for Chest Radiograph",
)
async def generate_integrated_gradients_endpoint(
    file: UploadFile = File(..., description="Chest X-ray image file (.png, .jpg, .jpeg, .dcm)"),
    steps: int = 12,
):
    if not file or not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No radiograph file was provided.")

    file_bytes = await file.read()
    result = xai_service.generate_chest_xray_integrated_gradients(file_bytes, file.filename, steps=steps)
    if result.get("status") == "error":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result.get("message", "IG failed."))
    return GradCAMResponse(**result)


@router.post(
    "/skin-lesion/gradcam",
    response_model=GradCAMResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Grad-CAM Saliency Map for Skin Lesion Dermoscopy",
)
async def generate_skin_lesion_gradcam_endpoint(
    file: UploadFile = File(..., description="Dermoscopy image file (.png, .jpg, .jpeg)")
):
    if not file or not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No dermoscopy image was provided.")

    file_bytes = await file.read()
    result = xai_service.generate_skin_lesion_gradcam(file_bytes, file.filename)
    if result.get("status") == "error":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result.get("message", "Grad-CAM failed."))
    return GradCAMResponse(**result)


@router.post(
    "/clinical/explain",
    status_code=status.HTTP_200_OK,
    summary="Generate Local Marginal Feature Attribution for Clinical ML Patient",
)
async def explain_clinical_patient_endpoint(patient: ClinicalPatientInput):
    result = xai_service.explain_clinical_patient(patient.model_dump())
    if result.get("status") == "error":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result.get("message", "Attribution failed."))
    return result
