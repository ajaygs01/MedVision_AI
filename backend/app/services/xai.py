import base64
import io
import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from PIL import Image

try:
    import torch
    import torchvision.transforms as transforms
except ImportError:
    torch = None
    transforms = None

try:
    import matplotlib
except ImportError:
    matplotlib = None

from app.services.chest_xray import chest_xray_service
from app.services.clinical_ml import clinical_ml_service
from app.services.skin_lesion import skin_lesion_service
from ml.skin_lesion.config import CLASS_NAMES, IDX_TO_CLASS

logger = logging.getLogger("medivision.services.xai")


def _to_data_url(img: Image.Image, max_dim: int = 512) -> str:
    thumb = img.convert("RGB")
    thumb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _render_cam_overlay(orig_rgb: Image.Image, cam_map: np.ndarray, alpha: float = 0.45):
    orig_size = orig_rgb.size
    if cam_map.max() > cam_map.min():
        cam_norm = (cam_map - cam_map.min()) / (cam_map.max() - cam_map.min())
    else:
        cam_norm = np.zeros_like(cam_map, dtype=np.float32)

    cam_pil = Image.fromarray((cam_norm * 255).astype(np.uint8)).resize(
        orig_size, resample=Image.Resampling.BILINEAR
    )
    cam_resized = np.array(cam_pil).astype(np.float32) / 255.0

    cmap = matplotlib.colormaps["jet"]
    heatmap_rgba = cmap(cam_resized)
    heatmap_rgb = (heatmap_rgba[:, :, :3] * 255).astype(np.uint8)
    heatmap_pil = Image.fromarray(heatmap_rgb)
    overlay_pil = Image.blend(orig_rgb, heatmap_pil, alpha=alpha)

    return _to_data_url(orig_rgb), _to_data_url(overlay_pil), _to_data_url(heatmap_pil)


class XAIService:
    """
    Multi-Modal Explainable AI (XAI) Service providing:
    - Grad-CAM for Chest X-ray ResNet-50 (layer4)
    - Integrated Gradients for Chest X-ray ResNet-50
    - Grad-CAM for Skin Lesion EfficientNet-B0 (features[-1])
    - Local marginal/Shapley-style feature attribution for Clinical ML
    All explanations are computed directly from live model forward/backward passes.
    """

    def __init__(self):
        self.target_layer_name = "layer4"

    def is_ready(self) -> bool:
        return (
            torch is not None
            and matplotlib is not None
            and (
                chest_xray_service.is_ready()
                or chest_xray_service.is_model_trained()
                or skin_lesion_service.is_ready()
                or skin_lesion_service.is_model_trained()
            )
        )

    def get_supported_methods(self) -> List[str]:
        methods = []
        if chest_xray_service.is_ready() or chest_xray_service.is_model_trained():
            methods.append("Grad-CAM (Chest X-ray ResNet-50 Layer4)")
            methods.append("Integrated Gradients (Chest X-ray ResNet-50)")
        if skin_lesion_service.is_ready() or skin_lesion_service.is_model_trained():
            methods.append("Grad-CAM (Skin Lesion EfficientNet-B0 Features)")
        if clinical_ml_service.is_ready():
            methods.append("Local Marginal Attribution (Clinical ML Pipeline)")
        return methods

    def generate_chest_xray_gradcam(
        self,
        file_bytes: bytes,
        filename: str,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        if not chest_xray_service.is_ready():
            if chest_xray_service.is_model_trained():
                chest_xray_service.load_model()

        if not chest_xray_service.is_ready() or chest_xray_service._model is None:
            return {
                "status": "not_trained",
                "message": "ResNet-50 model is unconfigured or not loaded.",
                "overlay_preview": None,
                "heatmap_preview": None,
                "target_layer": self.target_layer_name,
                "attribution_method": "Grad-CAM (Gradient-Weighted Class Activation Mapping)",
            }

        if matplotlib is None:
            return {
                "status": "error",
                "message": "Matplotlib is required for Grad-CAM colormap rendering.",
                "overlay_preview": None,
                "heatmap_preview": None,
            }

        try:
            pil_image = chest_xray_service.process_image_bytes(file_bytes, filename)
            if chest_xray_service._transform is None:
                raise RuntimeError("Transform pipeline uninitialized.")

            tensor = chest_xray_service._transform(pil_image).unsqueeze(0).to(chest_xray_service.device)
            tensor.requires_grad = True

            model = chest_xray_service._model
            model.eval()

            activations = []
            gradients = []

            def forward_hook(module, inp, output):
                activations.append(output)

            def backward_hook(module, grad_in, grad_out):
                gradients.append(grad_out[0])

            target_layer = getattr(model, self.target_layer_name)
            f_handle = target_layer.register_forward_hook(forward_hook)
            b_handle = target_layer.register_full_backward_hook(backward_hook)

            model.zero_grad()
            logits = model(tensor)
            logit_val = logits[0, 0]
            prob = float(torch.sigmoid(logit_val).item())

            target_score = logit_val if prob >= 0.5 else -logit_val
            target_score.backward()

            f_handle.remove()
            b_handle.remove()

            if not activations or not gradients:
                raise RuntimeError("Failed to capture feature activations or gradients from target layer.")

            act = activations[0].detach()
            grad = gradients[0].detach()
            weights = torch.mean(grad, dim=[2, 3], keepdim=True)
            cam = torch.sum(weights * act, dim=1, keepdim=True)
            cam = torch.relu(cam).squeeze().cpu().numpy()

            orig_url, overlay_url, heatmap_url = _render_cam_overlay(pil_image.convert("RGB"), cam, alpha=alpha)
            predicted_class = "Lung Opacity / Pneumonia" if prob >= 0.5 else "Normal / No Lung Opacity"

            return {
                "status": "success",
                "attribution_method": "Grad-CAM (Layer4 Feature Saliency)",
                "target_layer": f"ResNet-50 {self.target_layer_name} (Bottleneck Conv)",
                "prediction": predicted_class,
                "confidence": round(prob, 4),
                "threshold": 0.5,
                "filename": filename,
                "original_preview": orig_url,
                "overlay_preview": overlay_url,
                "heatmap_preview": heatmap_url,
                "explanation": (
                    "Warm red and yellow regions highlight localized anatomical zones driving the "
                    f"ResNet-50 prediction towards '{predicted_class}'. Cooler blue regions indicate "
                    "lower gradient attribution."
                ),
                "disclaimer": (
                    "Explainable AI visual saliency maps are research visualizations of CNN gradient flow "
                    "and do not constitute an anatomical or radiological boundary diagnosis."
                ),
            }
        except Exception as exc:
            logger.error(f"[XAIService] Grad-CAM generation failed: {exc}", exc_info=True)
            return {
                "status": "error",
                "message": f"Grad-CAM computation failed: {str(exc)}",
                "overlay_preview": None,
                "heatmap_preview": None,
                "target_layer": self.target_layer_name,
                "attribution_method": "Grad-CAM",
            }

    def generate_chest_xray_integrated_gradients(
        self,
        file_bytes: bytes,
        filename: str,
        steps: int = 12,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        if not chest_xray_service.is_ready():
            if chest_xray_service.is_model_trained():
                chest_xray_service.load_model()

        if not chest_xray_service.is_ready() or chest_xray_service._model is None:
            return {
                "status": "not_trained",
                "message": "ResNet-50 model is unconfigured or not loaded.",
                "overlay_preview": None,
                "heatmap_preview": None,
                "target_layer": "Input Pixel Attribution",
                "attribution_method": "Integrated Gradients",
            }

        try:
            pil_image = chest_xray_service.process_image_bytes(file_bytes, filename)
            input_tensor = chest_xray_service._transform(pil_image).unsqueeze(0).to(chest_xray_service.device)
            baseline = torch.zeros_like(input_tensor)
            model = chest_xray_service._model
            model.eval()

            with torch.no_grad():
                base_logit = model(input_tensor)[0, 0]
                prob = float(torch.sigmoid(base_logit).item())

            sign = 1.0 if prob >= 0.5 else -1.0
            scaled_grads = torch.zeros_like(input_tensor)
            n_steps = max(4, min(24, int(steps)))

            for i in range(1, n_steps + 1):
                coeff = float(i) / n_steps
                interp = (baseline + coeff * (input_tensor - baseline)).detach().requires_grad_(True)
                model.zero_grad()
                out = model(interp)[0, 0] * sign
                out.backward()
                if interp.grad is not None:
                    scaled_grads += interp.grad.detach()

            avg_grads = scaled_grads / n_steps
            ig = (input_tensor - baseline) * avg_grads
            attr_map = ig.abs().sum(dim=1).squeeze().cpu().numpy()

            # Smooth with gentle light pooling via PIL resize
            p99 = float(np.percentile(attr_map, 99)) if attr_map.size else 1.0
            if p99 > 0:
                attr_map = np.clip(attr_map / p99, 0.0, 1.0)

            orig_url, overlay_url, heatmap_url = _render_cam_overlay(pil_image.convert("RGB"), attr_map, alpha=alpha)
            predicted_class = "Lung Opacity / Pneumonia" if prob >= 0.5 else "Normal / No Lung Opacity"

            return {
                "status": "success",
                "attribution_method": f"Integrated Gradients ({n_steps}-step Riemann Path)",
                "target_layer": "Input Image Space (224x224 RGB Tensor)",
                "prediction": predicted_class,
                "confidence": round(prob, 4),
                "threshold": 0.5,
                "filename": filename,
                "original_preview": orig_url,
                "overlay_preview": overlay_url,
                "heatmap_preview": heatmap_url,
                "explanation": (
                    f"Integrated Gradients attributes pixel-level contribution relative to a zero baseline "
                    f"across {n_steps} interpolation steps for '{predicted_class}'."
                ),
                "disclaimer": (
                    "Pixel attribution maps reflect mathematical model sensitivity and are not clinically validated lesion masks."
                ),
            }
        except Exception as exc:
            logger.error(f"[XAIService] Integrated Gradients failed: {exc}", exc_info=True)
            return {
                "status": "error",
                "message": f"Integrated Gradients computation failed: {str(exc)}",
                "overlay_preview": None,
                "heatmap_preview": None,
                "target_layer": "Input Image Space",
                "attribution_method": "Integrated Gradients",
            }

    def generate_skin_lesion_gradcam(
        self,
        file_bytes: bytes,
        filename: str,
        alpha: float = 0.45,
    ) -> Dict[str, Any]:
        if not skin_lesion_service.is_ready():
            return {
                "status": "not_trained",
                "message": "Skin Lesion EfficientNet-B0 checkpoint is not loaded.",
                "overlay_preview": None,
                "heatmap_preview": None,
                "target_layer": "features[-1]",
                "attribution_method": "Grad-CAM (EfficientNet-B0)",
            }

        try:
            pil_image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            tensor = skin_lesion_service._transforms(pil_image).unsqueeze(0).to(skin_lesion_service.device)
            tensor.requires_grad = True

            model = skin_lesion_service.model
            model.eval()

            activations = []
            gradients = []

            def forward_hook(module, inp, output):
                activations.append(output)

            def backward_hook(module, grad_in, grad_out):
                gradients.append(grad_out[0])

            target_layer = model.features[-1]
            f_handle = target_layer.register_forward_hook(forward_hook)
            b_handle = target_layer.register_full_backward_hook(backward_hook)

            model.zero_grad()
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            top_idx = int(torch.argmax(probs).item())
            top_prob = float(probs[top_idx].item())
            logits[0, top_idx].backward()

            f_handle.remove()
            b_handle.remove()

            act = activations[0].detach()
            grad = gradients[0].detach()
            weights = torch.mean(grad, dim=[2, 3], keepdim=True)
            cam = torch.sum(weights * act, dim=1, keepdim=True)
            cam = torch.relu(cam).squeeze().cpu().numpy()

            top_code = IDX_TO_CLASS[top_idx]
            top_name = CLASS_NAMES.get(top_code, top_code)
            orig_url, overlay_url, heatmap_url = _render_cam_overlay(pil_image, cam, alpha=alpha)

            return {
                "status": "success",
                "attribution_method": "Grad-CAM (EfficientNet-B0 Last Conv Block)",
                "target_layer": "EfficientNet-B0 features[-1]",
                "prediction": f"{top_name} ({top_code})",
                "confidence": round(top_prob, 4),
                "threshold": 0.5,
                "filename": filename,
                "original_preview": orig_url,
                "overlay_preview": overlay_url,
                "heatmap_preview": heatmap_url,
                "explanation": (
                    f"Warm regions show dermoscopic texture/pigment features most strongly activating "
                    f"the EfficientNet-B0 prediction for '{top_name}' ({top_code})."
                ),
                "disclaimer": (
                    "Academic research saliency map. Not clinically validated for dermatological diagnosis."
                ),
            }
        except Exception as exc:
            logger.error(f"[XAIService] Skin Lesion Grad-CAM failed: {exc}", exc_info=True)
            return {
                "status": "error",
                "message": f"Skin Lesion Grad-CAM computation failed: {str(exc)}",
                "overlay_preview": None,
                "heatmap_preview": None,
                "target_layer": "features[-1]",
                "attribution_method": "Grad-CAM (EfficientNet-B0)",
            }

    def explain_clinical_patient(self, patient_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Computes genuine local marginal feature attribution (leave-one-feature-at-baseline SHAP approximation)
        directly from the trained scikit-learn Clinical ML pipeline and real UCI Cleveland training medians.
        """
        predictor = clinical_ml_service.predictor
        if not predictor.is_ready():
            return {
                "status": "not_trained",
                "message": "Clinical ML model is not loaded.",
                "attributions": [],
            }

        try:
            from ml.clinical_ml.dataset import get_train_val_test_data
            data = get_train_val_test_data()
            X_train = data["X_train"]
            feature_cols = predictor.feature_cols

            baseline = {}
            for col in feature_cols:
                series = X_train[col].dropna()
                if col in ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]:
                    baseline[col] = float(series.mode().iloc[0])
                else:
                    baseline[col] = float(series.median())

            row = {col: patient_dict.get(col, baseline[col]) for col in feature_cols}
            base_prob = float(predictor.pipeline.predict_proba(pd.DataFrame([baseline])[feature_cols])[0, 1])
            pred_prob = float(predictor.pipeline.predict_proba(pd.DataFrame([row])[feature_cols])[0, 1])

            attributions = []
            for col in feature_cols:
                # Marginal contribution when replacing feature with cohort baseline
                perturbed = dict(row)
                perturbed[col] = baseline[col]
                pert_prob = float(predictor.pipeline.predict_proba(pd.DataFrame([perturbed])[feature_cols])[0, 1])
                delta = pred_prob - pert_prob
                attributions.append({
                    "feature": col,
                    "patient_value": row[col],
                    "cohort_baseline": round(baseline[col], 2),
                    "contribution": round(delta, 4),
                    "direction": "increases_risk" if delta > 0.0005 else "decreases_risk" if delta < -0.0005 else "neutral",
                })

            attributions.sort(key=lambda x: abs(x["contribution"]), reverse=True)
            return {
                "status": "success",
                "method": "Local Marginal Baseline Attribution (SHAP-style Perturbation)",
                "baseline_probability": round(base_prob, 4),
                "predicted_probability": round(pred_prob, 4),
                "attributions": attributions,
                "disclaimer": (
                    "Local feature attributions explain how individual patient attributes shift the "
                    "model's predicted probability relative to the UCI Cleveland training cohort baseline."
                ),
            }
        except Exception as exc:
            logger.error(f"[XAIService] Clinical attribution failed: {exc}", exc_info=True)
            return {
                "status": "error",
                "message": f"Clinical attribution failed: {str(exc)}",
                "attributions": [],
            }


xai_service = XAIService()
