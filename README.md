# MediVision AI • Multi-Disease Medical AI Research Platform

> **Final-Year Major Research Project**  
> **Status:** Complete Multi-Disease Research Platform (CPU-validated Academic Prototypes)  
> **Clinical Notice:** All models and outputs are academic research prototypes. They are **not** clinically validated and must never be used as standalone medical diagnoses.

---

## Overview

MediVision AI integrates five medical AI/ML pipelines, a multi-modal Explainable AI (XAI) suite, a grounded RAG Medical Research Assistant, a centralized Model Evaluation Dashboard, MongoDB Atlas/Local history persistence, PDF report generation, and Docker deployment configs.

| Module | Architecture | Dataset | Backend | Frontend |
|---|---|---|---|---|
| **Chest X-ray Analysis** | ResNet-50 (Binary Lung Opacity) | RSNA Pneumonia Detection Challenge | `/api/imaging/chest-xray/classify` | `ChestXRayWorkbench.tsx` |
| **Brain MRI Segmentation** | 3D U-Net (WT / TC / ET) | BraTS 2020 Multi-Modal MRI | `/api/brain-mri/*` | `BrainMRIWorkbench.tsx` |
| **Skin Lesion Analysis** | EfficientNet-B0 (7-class) | HAM10000 / ISIC Archive | `/api/skin-lesion/*` | `SkinLesionWorkbench.tsx` |
| **YOLO Detection** | YOLOv8n (Opacity Localization) | RSNA Darknet Subset | `/api/yolo/*` | `YOLODetectionWorkbench.tsx` |
| **Clinical Risk Prediction** | Scikit-Learn CV-Selected Pipeline (`LogisticRegression` vs `RF`/`ET`/`GB`/`HGB`) | UCI Cleveland Heart Disease | `/api/clinical-ml/*` | `ClinicalMLWorkbench.tsx` |
| **Explainable AI (XAI)** | Grad-CAM (CXR & Skin), Integrated Gradients (CXR), Local Marginal Attribution (Clinical ML) | Runtime Model Hooks | `/api/xai/*` | `ExplainableAIWorkbench.tsx` |
| **Medical Research Assistant** | TF-IDF Vector Store + Extractive Grounded RAG + Optional Live PubMed E-utilities | Curated Corpus + User Uploads | `/api/rag/*` | `ResearchAssistantWorkbench.tsx` |
| **Model Evaluation** | Live `metrics.json` & Plot Server | Saved Evaluation Artifacts | `/api/evaluation/*` | `ModelEvaluationWorkbench.tsx` |
| **Settings & Diagnostics** | Runtime / DB / Artifact Telemetry | Live System Check | `/api/system/diagnostics` | `SettingsWorkbench.tsx` |

---

## Actual Validated Evaluation Results (2026-12-27)

All numbers below come directly from saved `metrics.json` artifacts produced on this machine:

| Model | Split / Sample Size | Key Metrics | Artifact Location |
|---|---|---|---|
| **Chest X-ray (ResNet-50)** | RSNA stratified held-out test (`n=150`) | Acc `0.8867`, **ROC-AUC `0.9364`**, Prec `0.7931`, Sens `0.6765`, Spec `0.9483`, F1 `0.7302` | `backend/model_artifacts/chest_xray/metrics.json` |
| **Clinical ML (LogisticRegression winner)** | UCI Cleveland 5-fold CV + test (`n=31`) | CV AUC `0.9018 ± 0.0142`, **Test ROC-AUC `0.9580`**, Acc `0.8387`, Sens `0.8571`, Spec `0.8235`, F1 `0.8276` | `backend/model_artifacts/clinical_ml/metrics.json` |
| **Brain MRI (3D U-Net, experimental)** | BraTS subset (`10` train / `5` val / `2` test, 8 epochs) | Best Val Mean Dice **`0.5575`** (WT `0.7359`, TC `0.5794`, ET `0.3572`); Test Mean **`0.3384`** (WT `0.5459`, TC `0.3354`, ET `0.1338`) | `backend/model_artifacts/brain_mri/custom_10p_3e/metrics.json` |
| **Skin Lesion (EfficientNet-B0)** | HAM10000 zero-leakage val (`n=1998`, 3 epochs) | Acc `0.6537`, BalAcc `0.2461`, Macro F1 `0.2233` (imbalanced; `DF`/`VASC` recall `0.0`) | `backend/model_artifacts/skin_lesion/metrics.json` |
| **YOLO Detection (YOLOv8n)** | RSNA Darknet (`150` train / `30` val / `20` test, `imgsz=320`) | Val mAP@50 `0.1643`, R `0.875`, P `0.010`; Holdout Test mAP@50 `0.0333`, R `0.700`, P `0.0039` | `backend/model_artifacts/yolo_detection/metrics.json` |

---

## Local Development (Windows PowerShell)

### Backend (FastAPI on port `8001`)
```powershell
cd C:\Users\gsaja\OneDrive\Desktop\MediVision-AI\backend
.\.venv\Scripts\python.exe run.py
```
- API Docs: `http://localhost:8001/docs`
- Health: `http://localhost:8001/api/health`
- Models Status: `http://localhost:8001/api/models/status`
- Evaluation Summary: `http://localhost:8001/api/evaluation/summary`
- RAG Status: `http://localhost:8001/api/rag/status`
- System Diagnostics: `http://localhost:8001/api/system/diagnostics`

### Frontend (Vite + React on port `5173`)
```powershell
cd C:\Users\gsaja\OneDrive\Desktop\MediVision-AI\frontend
npm run dev
```
- Web UI: `http://localhost:5173`

### Automated Testing & Build
```powershell
# Backend pytest suite
cd backend
.\.venv\Scripts\pytest.exe -v

# Frontend TypeScript check & production build
cd ..\frontend
npm run build
```

---

## Docker Deployment

Production Docker configs are included (`backend/Dockerfile`, `frontend/Dockerfile`, `frontend/nginx.conf`, `docker-compose.yml`, `.dockerignore`):

```bash
docker compose up --build -d
```
- Frontend (Nginx + `/api` reverse proxy): `http://localhost:8080`
- Backend API: `http://localhost:8001`
- MongoDB: internal service `mongodb:27017` (override via `MONGODB_URI` env var for MongoDB Atlas)

Never commit `.env` files, API keys, or database credentials.

---

## Key Limitations & Future Scope
- **Compute Constraint:** Local machine is CPU-only (`i5-12450H`, 16 GB RAM). Full-cohort GPU training is recommended for Brain MRI 3D U-Net (`unet3d_best.pth` production promotion), Skin Lesion class-weighted training (`ml/skin_lesion/train.py --resume`), and higher-resolution (`512–640px`) YOLOv8n/s detection.
- **RAG Synthesis:** Runs in grounded extractive mode out-of-the-box with zero external API keys required; optional LLM synthesis can be added when an API key is supplied.
- **Clinical Validation:** None of the prototypes have undergone multi-center prospective clinical trials or regulatory review.


---

## Authentication, RBAC & User Management

See [docs/AUTHENTICATION_SYSTEM.md](docs/AUTHENTICATION_SYSTEM.md) for the complete security architecture, MongoDB collections (`users`, `refresh_tokens`, `revoked_access_tokens`, `password_reset_tokens`), RBAC roles (`USER`, `RESEARCHER`, `ADMIN`), API endpoints, SMTP password reset configuration, and frontend routes (`/login`, `/register`, `/forgot-password`, `/reset-password`, `/profile`, `/admin`).

### Create an Admin Account (CLI Only)
Public registration never permits `ADMIN`. Create or promote an admin locally:
```powershell
cd backend
.\.venv\Scripts\python.exe scripts/create_admin.py --email admin@medivision.ai --name "System Admin"
```

### Security Highlights
- `bcrypt` (cost 12) password hashing — never stores plaintext passwords.
- Short-lived HS256 JWT access tokens (`30 min`) with `jti` revocation on logout.
- Rotated CSPRNG refresh tokens stored as SHA-256 hashes and delivered via HTTP-only `SameSite=Lax` cookie (`Secure` in production).
- Rate limiting on `/api/auth/login`, `/register`, `/forgot-password`, and `/reset-password`.
- Strict backend ownership isolation on `/api/history` and `ADMIN`-only guards on `/api/admin/*` and `/api/system/diagnostics`.
