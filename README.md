# MediVision AI • Multi-Disease Medical AI Research Platform

> **Final-Year Major Research Project**  
> **Status:** Complete Multi-Disease Research Platform (`7 / 7` Pipelines Active · RBAC Authentication · RAG Assistant · Evaluation Dashboard · Docker Ready)  
> **Clinical Integrity Notice:** All models, predictions, saliency maps, and literature responses are **academic research prototypes**. They are **not** clinically validated and must **never** be used as standalone medical diagnoses or surgical plans.

---

## 1. Project Overview

**MediVision AI** is a full-stack, multi-modal biomedical AI research platform combining five medical machine learning / deep learning pipelines, multi-modal Explainable AI (XAI), a grounded Retrieval-Augmented Generation (RAG) medical research assistant, secure JWT/RBAC user management, MongoDB persistence, PDF report generation, and a live evaluation dashboard.

### Key Capabilities
- **7 Active Research Pipelines:** Chest X-ray Classification, Brain MRI 3D Segmentation, Skin Lesion Classification, YOLO Opacity Localization, Clinical Tabular Risk Prediction, Multi-Modal Explainable AI, and Medical Research Assistant (RAG).
- **Secure Authentication & RBAC:** `bcrypt` password hashing, short-lived JWT access tokens (`jti` revocation), rotated HTTP-only refresh cookies, password reset flow, personal analysis history isolation, and an Admin Governance Dashboard.
- **Interactive React Workbenches:** Dedicated UI views with real uploads, slice viewers, bounding boxes, probability distributions, saliency overlays, and downloadable PDF clinical research reports.
- **Real Metrics & Transparency:** Centralized Model Evaluation Dashboard serving actual persisted `metrics.json` artifacts and matplotlib evaluation plots (zero mock predictions or fabricated numbers).

---

## 2. How the Project Works (End-to-End Workflow)

```mermaid
flowchart LR
    U["User / Researcher / Admin"] --> FE["React + TypeScript + Vite Frontend"]
    FE -->|"Bearer JWT + HTTP-only Cookie"| API["FastAPI Backend (:8001)"]
    API --> AUTH["Auth & RBAC Layer (bcrypt + PyJWT)"]
    AUTH --> DB["MongoDB (Atlas / Local Fallback)"]
    API --> ML["AI/ML Inference Services"]
    ML --> CXR["ResNet-50 (Chest X-ray)"]
    ML --> MRI["3D U-Net (Brain MRI)"]
    ML --> SKIN["EfficientNet-B0 (Skin Lesion)"]
    ML --> YOLO["YOLOv8n (Localization)"]
    ML --> CLIN["Scikit-Learn CV Model (Clinical ML)"]
    ML --> XAI["XAI (Grad-CAM / IG / Local Attr)"]
    ML --> RAG["TF-IDF RAG + Optional PubMed"]
    API --> PDF["ReportLab PDF Generator"]
    API --> EVAL["Evaluation Artifacts (metrics.json + PNGs)"]
```

### Step-by-Step Working Flow
1. **Authentication & Session:** Users register (`USER` or `RESEARCHER` only; `ADMIN` is CLI-only) and sign in via `/login`. FastAPI verifies credentials with `bcrypt`, issues a 30-minute HS256 JWT access token, and sets a rotated HTTP-only refresh cookie (`medivision_refresh`).
2. **Input Upload & Validation:** From any workbench, the user uploads a medical scan (`.dcm`, `.png`, `.jpg`, `.nii`, `.nii.gz`, `.zip`) or submits 13 structured EHR parameters. Backend validates file format, size, and integrity before running inference.
3. **Preprocessing:**
   - *Chest X-ray:* DICOM `MONOCHROME1` inversion, min-max `[0, 255]` scaling, resize `224×224`, ImageNet normalization.
   - *Brain MRI:* 4-channel loading (`FLAIR`, `T1`, `T1ce`, `T2`), channel-wise non-zero z-score normalization, BraTS label `4 → 3` remap, `(64, 96, 96)` 3D patch crop/pad.
   - *Skin Lesion:* RGB conversion, resize `224×224`, ImageNet normalization.
   - *YOLO:* Radiograph preprocessing to `imgsz=320`, confidence & NMS IoU thresholding.
   - *Clinical ML:* Encapsulated `ColumnTransformer` (median/mode imputation, `StandardScaler`, `OneHotEncoder`) fitted strictly inside training folds.
4. **Live Model Inference:** Pre-loaded PyTorch / Ultralytics / Scikit-Learn artifacts execute forward passes on CPU (or CUDA when available) and return structured predictions, probabilities, bounding boxes, or 3D segmentation masks (`WT`, `TC`, `ET`).
5. **Explainability (XAI):** Generates visual Grad-CAM heatmaps (Chest X-ray & Skin Lesion), Integrated Gradients (Chest X-ray), multi-planar MRI overlays (`axial`/`coronal`/`sagittal`), or local marginal feature attributions (Clinical ML).
6. **Persistence & Ownership Isolation:** Authenticated analyses are tagged with `user_id`, `user_role`, `analysis_type`, and `model_version` in MongoDB `analysis_history`. Users can only view or delete their own records (`403` for cross-user access; `ADMIN` has governance access).
7. **Report Generation & Evaluation:** Users export PDF analysis summaries via ReportLab, while the Model Evaluation Dashboard reads real saved `metrics.json` files and plots across all 5 ML pipelines.

---

## 3. Technologies Used

| Layer | Technologies |
|---|---|
| **Frontend** | React 19, TypeScript 6, Vite 8, Tailwind CSS v4, React Router, Lucide React, Recharts, Oxlint |
| **Backend** | Python 3.10+ (verified on 3.14), FastAPI, Uvicorn, Pydantic v2, pydantic-settings, Python-Multipart |
| **AI / Deep Learning** | PyTorch 2.x, Torchvision, Ultralytics YOLOv8, Scikit-Learn, NumPy, Pandas, SciPy, Joblib |
| **Medical Imaging** | NiBabel (`.nii` / `.nii.gz`), PyDICOM (`.dcm`), Pillow (PIL), Matplotlib (heatmaps & plots) |
| **RAG & Literature** | Scikit-Learn `TfidfVectorizer` + cosine similarity, chunked persistent index, NCBI PubMed E-utilities API (optional live search), optional `pypdf` |
| **Database** | MongoDB Atlas via Motor (async) & PyMongo with automatic fallback to Local MongoDB (`127.0.0.1:27017`) |
| **Security & Auth** | `bcrypt` (cost 12), `PyJWT` (HS256), `email-validator`, SHA-256 hashed refresh/reset tokens, HTTP-only `SameSite=Lax` cookies, sliding-window rate limiting, SMTP email service |
| **Reporting & Testing** | ReportLab (PDF), Pytest, pytest-asyncio, HTTPX, FastAPI TestClient |
| **Deployment** | Docker, Docker Compose, Nginx reverse proxy |

---

## 4. Datasets Used

Raw datasets are excluded from Git via `.gitignore` (see `datasets/README.md` for local setup).

| Modality / Module | Dataset | Size / Structure | Leakage Prevention |
|---|---|---|---|
| **Chest X-ray** | RSNA Pneumonia Detection Challenge | `26,684` train radiographs (`stage_2_train_images/` + `stage_2_train_labels.csv`) | Stratified patient-level split (`80/10/10`, `seed=42`: `21,347` / `2,668` / `2,669`) |
| **Brain MRI** | MICCAI BraTS 2020 Multi-Modal Cohort | `309` complete unique patient studies (`FLAIR`, `T1`, `T1ce`, `T2`, `seg`) | Deduplicated patient-level split (`80/10/10`, `seed=42`: `247` / `30` / `32`) |
| **Skin Lesion** | HAM10000 / ISIC Archive | `10,015` dermoscopy images across 7 classes (`MEL`, `NV`, `BCC`, `AKIEC`, `BKL`, `DF`, `VASC`) | Zero-leakage `lesion_id` grouping (`80/20`, `seed=42`) |
| **YOLO Detection** | RSNA Pneumonia Darknet Subset | `150` train / `30` val / `20` untouched test images (`datasets/yolo_rsna/data.yaml`) | Dedicated holdout test split preserved untouched |
| **Clinical ML** | UCI Cleveland Heart Disease Cohort | `303` patient records, `13` clinical features (`datasets/clinical_heart/`) | Stratified `80/10/10` split + 5-fold CV with in-pipeline preprocessing |
| **RAG Assistant** | Curated Biomedical Corpus + User Uploads | 6 seeded domain documents + dynamic `.txt`/`.md`/`.csv`/`.json`/`.pdf` ingestion + optional PubMed | Grounded extractive citations with relevance scores |

---

## 5. AI / ML Models & Actual Evaluation Results

All metrics below come directly from saved `metrics.json` evaluation artifacts generated on this project (CPU-only `i5-12450H`, 16 GB RAM, PyTorch `2.14.1+cpu`).

| Model | Architecture | Task | Split / Cohort | Actual Metrics | Artifact Path |
|---|---|---|---|---|---|
| **Chest X-ray Classifier** | ResNet-50 (Transfer Learning) | Binary Lung Opacity / Pneumonia | RSNA stratified held-out test (`n=150`) | Acc **`0.8867`**, **ROC-AUC `0.9364`**, Prec `0.7931`, Sens `0.6765`, Spec `0.9483`, F1 `0.7302` | `backend/model_artifacts/chest_xray/metrics.json` |
| **Brain MRI Segmenter** | 4-Channel 3D U-Net (`InstanceNorm3d` + skip connections) | Multi-class Tumor Segmentation (`WT`, `TC`, `ET`) | BraTS CPU run (`40` train / `10` val / **`32` test**, warm-started) | Best Val Mean Dice **`0.5719`** · **Test (`n=32`):** WT **`0.7391`**, TC **`0.5094`**, ET **`0.5056`**, Mean Dice **`0.5847`**, IoU `0.4651`, Prec `0.5826`, Rec `0.7086` | `backend/model_artifacts/brain_mri/metrics.json` |
| **Skin Lesion Classifier** | EfficientNet-B0 | 7-Class Dermoscopy Classification | HAM10000 zero-leakage val (`n=1,998`, 3 epochs) | Acc `0.6537`, BalAcc `0.2461`, Macro F1 `0.2233` (imbalanced baseline; `train.py` upgraded with `--resume` & class weights) | `backend/model_artifacts/skin_lesion/metrics.json` |
| **Object Detector** | YOLOv8n (`imgsz=320`) | Lung Opacity Bounding Boxes | RSNA Darknet (`150` train / `30` val / `20` test) | Val mAP@50 `0.1643`, R `0.875`, P `0.010` · Test mAP@50 `0.0333`, R `0.700`, P `0.0039` | `backend/model_artifacts/yolo_detection/metrics.json` |
| **Clinical Risk Predictor** | CV-Selected Pipeline (`LogisticRegression` vs RF/ET/GB/HGB) | Binary Cardiovascular Risk | UCI Cleveland 5-fold CV + test (`n=31`) | CV AUC **`0.9018 ± 0.0142`**, **Test ROC-AUC `0.9580`**, Acc `0.8387`, Sens `0.8571`, Spec `0.8235`, F1 `0.8276` | `backend/model_artifacts/clinical_ml/metrics.json` |
| **Explainable AI Engine** | Grad-CAM, Integrated Gradients, Local Marginal Attribution | Interpretability & Saliency | Runtime forward/backward hooks | ResNet-50 `layer4` Grad-CAM + IG, EfficientNet-B0 `features[-1]` Grad-CAM, Clinical ML baseline perturbation | Runtime |
| **RAG Research Assistant** | TF-IDF Vector Index + Cosine Retrieval | Cited Biomedical Q&A | Curated corpus + optional PubMed | Extractive grounded synthesis with source citations (no external LLM key required) | `backend/model_artifacts/rag_index/` |

---

## 6. REST API Endpoints

Interactive OpenAPI / Swagger documentation is available at `http://localhost:8001/docs`.

### System & Governance
| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/` | Public | Platform metadata & endpoint directory |
| `GET` | `/api/health` | Public | API health & MongoDB connectivity status |
| `GET` | `/api/models/status` | Public | Live readiness & weights verification across all 7 pipelines |
| `GET` | `/api/evaluation/summary` | Public | Aggregated real `metrics.json` & available plot URLs |
| `GET` | `/api/evaluation/plots/{plot_key}` | Public | Serves confusion matrix, ROC, and PR curve images |
| `GET` | `/api/system/diagnostics` | `ADMIN` | Live runtime, disk, DB, package & artifact status (no secrets) |

### Authentication & User Management
| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `POST` | `/api/auth/register` | Public (rate-limited) | Register `USER` or `RESEARCHER` (`ADMIN` blocked) |
| `POST` | `/api/auth/login` | Public (rate-limited) | Authenticate & issue JWT + HTTP-only refresh cookie |
| `POST` | `/api/auth/refresh` | Refresh Cookie | Rotate refresh token & issue new JWT |
| `POST` | `/api/auth/logout` | Bearer | Revoke JWT `jti` & refresh token, clear cookie |
| `GET` | `/api/auth/me` | Bearer | Fetch authenticated user |
| `POST` | `/api/auth/forgot-password` | Public (rate-limited) | Generate single-use hashed reset token (+ SMTP email if set) |
| `POST` | `/api/auth/reset-password` | Public (rate-limited) | Reset password & revoke prior sessions |
| `GET` / `PUT` | `/api/users/profile` | Bearer | View or update full name & phone |
| `POST` | `/api/users/avatar` | Bearer | Upload JPEG/PNG/WebP avatar (max 2 MB, resized to 256px) |
| `PUT` | `/api/users/change-password` | Bearer | Verify current password, update hash & revoke other sessions |
| `GET` | `/api/history` | Bearer | List user-scoped analysis history (`ADMIN` sees all) |
| `GET` / `DELETE` | `/api/history/{analysis_id}` | Owner / `ADMIN` | Retrieve or delete single record (`403` for other users) |
| `GET` | `/api/admin/users` | `ADMIN` | Paginated user list with search, role & status filters |
| `GET` | `/api/admin/statistics` | `ADMIN` | User counts, modality breakdown & system telemetry |
| `PUT` | `/api/admin/users/{user_id}/role` | `ADMIN` | Change user role (self-demotion prevented) |
| `PUT` | `/api/admin/users/{user_id}/status` | `ADMIN` | Activate / deactivate user account |

### AI / ML Inference, XAI, RAG & Reports
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/imaging/chest-xray/classify` | ResNet-50 chest radiograph classification (`.dcm`, `.png`, `.jpg`) + Grad-CAM |
| `GET` | `/api/imaging/history` | Analysis history list (scoped when authenticated) |
| `GET` | `/api/brain-mri/status` | Brain MRI checkpoint, smoke-test & dataset status |
| `POST` | `/api/brain-mri/validate` | Validate NIfTI (`.nii`/`.nii.gz`) or ZIP study archive |
| `POST` | `/api/brain-mri/segment` | 3D U-Net volumetric tumor segmentation (`WT`, `TC`, `ET`) |
| `GET` | `/api/brain-mri/slice` | Multi-planar slice extraction (`axial`, `coronal`, `sagittal`) |
| `GET` | `/api/skin-lesion/status` | Skin Lesion model readiness |
| `POST` | `/api/skin-lesion/classify` | EfficientNet-B0 7-class dermoscopy classification |
| `GET` | `/api/yolo/status` | YOLO detector readiness & metrics |
| `POST` | `/api/yolo/detect` | YOLOv8n opacity localization with bounding boxes |
| `POST` | `/api/clinical-ml/predict` | Cardiovascular risk stratification (13 EHR features) |
| `GET` | `/api/clinical-ml/model-info` | CV comparison, test metrics, confusion matrix & top features |
| `GET` | `/api/xai/status` | Supported XAI methods |
| `POST` | `/api/xai/gradcam` | Chest X-ray ResNet-50 Grad-CAM overlay & heatmap |
| `POST` | `/api/xai/integrated-gradients` | Chest X-ray Integrated Gradients pixel attribution |
| `POST` | `/api/xai/skin-lesion/gradcam` | Skin Lesion EfficientNet-B0 Grad-CAM |
| `POST` | `/api/xai/clinical/explain` | Clinical ML local marginal baseline attribution |
| `GET` | `/api/rag/status` | RAG vector index status & counts |
| `GET` | `/api/rag/documents` | List indexed biomedical documents |
| `POST` | `/api/rag/query` | Cited grounded Q&A (+ optional live PubMed) |
| `POST` | `/api/rag/ingest` / `/api/rag/ingest-file` | Ingest custom research text or files |
| `GET` | `/api/rag/pubmed` | Live NCBI PubMed E-utilities search |
| `GET` / `POST` | `/api/reports/{record_id}` / `/api/reports/generate` | Download ReportLab PDF analysis report |

---

## 7. Project Structure

```text
MediVision-AI/
├── backend/
│   ├── app/
│   │   ├── api/endpoints/     # auth, users, history, admin, imaging, brain_mri, skin_lesion, yolo, clinical_ml, xai, rag, evaluation, diagnostics, models, health
│   │   ├── core/              # config.py, security.py, auth_deps.py
│   │   ├── db/                # mongodb.py, auth_db.py
│   │   ├── schemas/           # Pydantic v2 request/response models
│   │   └── services/          # ML inference, XAI, RAG, email & PDF report services
│   ├── scripts/create_admin.py
│   ├── tests/                 # Pytest unit & integration suites
│   ├── Dockerfile
│   ├── requirements.txt
│   └── run.py
├── frontend/
│   ├── src/
│   │   ├── components/        # auth, common (AmbientBackground), dashboard, layout, workbench
│   │   ├── context/           # AuthContext, AnalysisContext
│   │   ├── pages/             # Login, Register, ForgotPassword, ResetPassword, Profile, PrivateHistory, AdminDashboard
│   │   ├── services/          # api.ts, authApi.ts
│   │   ├── types/             # TypeScript interfaces
│   │   └── App.tsx
│   ├── Dockerfile
│   ├── nginx.conf
│   └── package.json
├── ml/
│   ├── brain_mri/             # 3D U-Net dataset, model, losses, train, evaluate
│   ├── chest_xray/cnn/        # ResNet-50 pipeline & evaluate_full.py
│   ├── clinical_ml/           # Preprocessing, train, predict, evaluate_compare.py
│   ├── skin_lesion/           # EfficientNet-B0 resumable class-weighted pipeline
│   └── yolo_detection/        # YOLOv8n pipeline
├── docs/
│   ├── AUTHENTICATION_SYSTEM.md
│   └── PROJECT_COMPLETION_MASTER_PLAN.md
├── docker-compose.yml
├── .dockerignore
└── README.md
```

---

## 8. Getting Started (Windows PowerShell)

### Prerequisites
- Python `3.10+`
- Node.js `18+` and `npm`
- MongoDB Atlas URI or Local MongoDB (`127.0.0.1:27017`)

### 1. Environment Configuration
Copy `.env.example` to `backend/.env` (and set `VITE_API_BASE_URL=http://localhost:8001` in `frontend/.env`):

```ini
PROJECT_NAME="MediVision AI Research Platform"
ENVIRONMENT="development"
HOST="0.0.0.0"
PORT=8001
API_V1_PREFIX="/api"
CORS_ORIGINS=["http://localhost:5173","http://127.0.0.1:5173"]

# Database
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
MONGODB_DB_NAME=medivision_ai

# Auth & Security (set strong random JWT_SECRET_KEY & AUTH_COOKIE_SECURE=true in production)
JWT_SECRET_KEY=replace-with-long-random-secret
JWT_ACCESS_TOKEN_EXPIRE_MINUTES=30
REFRESH_TOKEN_EXPIRE_DAYS=7
REFRESH_TOKEN_REMEMBER_DAYS=30
FRONTEND_BASE_URL=http://localhost:5173

# Optional SMTP (for password reset emails)
SMTP_HOST=
SMTP_PORT=587
SMTP_USER=
SMTP_PASSWORD=
SMTP_FROM=
SMTP_USE_TLS=true
```

### 2. Start Backend
```powershell
cd backend
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```
- API: `http://localhost:8001` · Swagger Docs: `http://localhost:8001/docs`

### 3. Create an Admin Account (CLI Only)
Public registration never permits `ADMIN`. Create or promote an admin locally:
```powershell
cd backend
.\.venv\Scripts\python.exe scripts/create_admin.py --email admin@medivision.ai --name "System Admin"
```

### 4. Start Frontend
```powershell
cd frontend
npm install
npm run dev
```
- Web App: `http://localhost:5173` (redirects unauthenticated users to `/login`)

---

## 9. Training & Evaluation Commands

```powershell
# Brain MRI 3D U-Net (resume on GPU for full 247/30/32 BraTS cohort)
python -m ml.brain_mri.train --resume --epochs 30 --batch-size 2 --device auto --patience 6

# Skin Lesion EfficientNet-B0 (resumable + dampened inverse-frequency class weights)
python -m ml.skin_lesion.train --resume --epochs 15 --batch-size 8

# Clinical ML 5-model stratified CV comparison + test plots
python -m ml.clinical_ml.evaluate_compare

# Chest X-ray ResNet-50 stratified held-out evaluation + ROC/CM plots
python -m ml.chest_xray.cnn.evaluate_full
```

---

## 10. Testing & Verification

```powershell
# Backend full test suite (auth, RBAC, history isolation, ML, XAI, RAG, evaluation, DB)
cd backend
.\.venv\Scripts\pytest.exe -v

# Frontend lint & production build
cd ..\frontend
npm run lint
npm run build
```

---

## 11. Docker Deployment

```bash
docker compose up --build -d
```
- **Frontend (Nginx + `/api` proxy):** `http://localhost:8080`
- **Backend API:** `http://localhost:8001`
- **MongoDB:** internal `mongodb:27017` (override via `MONGODB_URI` for Atlas)

See [docs/AUTHENTICATION_SYSTEM.md](docs/AUTHENTICATION_SYSTEM.md) and [docs/PROJECT_COMPLETION_MASTER_PLAN.md](docs/PROJECT_COMPLETION_MASTER_PLAN.md) for detailed security architecture and project tracking.

---

## 12. Limitations & Future Scope
- **Hardware Constraints:** Local training was run on CPU-only (`i5-12450H`, 16 GB RAM). GPU training is recommended to scale Brain MRI to the full `247`-patient cohort, run multi-epoch class-weighted Skin Lesion retraining, and train YOLOv8 at `512–640px`.
- **RAG Synthesis:** Runs in key-free extractive grounded mode by default; external LLM synthesis can be plugged in when an API key is configured.
- **Clinical Disclaimer:** None of the models have undergone prospective multi-center clinical trials or regulatory clearance.
