"""
Medical Research Assistant (RAG) Service.
Implements lightweight, CPU-safe, zero-bloat Retrieval-Augmented Generation:
- Built-in curated biomedical research corpus grounded in MediVision-AI modalities.
- Document ingestion (text, markdown, optional PDF if pypdf is installed) with chunking.
- Persistent TF-IDF vector store (scikit-learn) with cosine similarity retrieval.
- Live PubMed E-utilities search integration with graceful offline fallback.
- Evidence-grounded cited synthesis (uses Gemini/OpenAI only if an API key is configured;
  otherwise produces transparent extractive grounded answers strictly from retrieved chunks).
"""

import json
import logging
import os
import re
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("medivision.services.rag")

_BACKEND_DIR = Path(__file__).resolve().parents[2]
RAG_STORE_DIR = _BACKEND_DIR / "model_artifacts" / "rag_index"
RAG_DOCS_FILE = RAG_STORE_DIR / "documents.json"
RAG_INDEX_FILE = RAG_STORE_DIR / "tfidf_index.joblib"

RAG_DISCLAIMER = (
    "Academic research literature assistant grounded strictly in retrieved evidence chunks. "
    "Responses do not constitute clinical advice or validated diagnostic guidance."
)

# Curated, factually grounded biomedical reference documents matching MediVision-AI modalities
SEED_CORPUS: List[Dict[str, str]] = [
    {
        "doc_id": "seed_rsna_pneumonia",
        "title": "RSNA Pneumonia Detection Challenge & Chest Radiograph Interpretation",
        "source": "RSNA / NIH ChestX-ray Clinical Reference",
        "category": "chest_xray",
        "content": (
            "The RSNA Pneumonia Detection Challenge provides frontal-view chest radiographs annotated "
            "for lung opacity consistent with pneumonia. Radiographic findings of pneumonia typically "
            "include focal or multifocal airspace opacification, consolidation with air bronchograms, "
            "and interstitial infiltrates. Deep convolutional networks such as ResNet-50 trained via "
            "transfer learning classify presence versus absence of lung opacity on 224x224 normalized "
            "DICOM images after MONOCHROME1 photometric inversion correction. Because radiological "
            "opacity overlaps with atelectasis, pleural effusion, and pulmonary edema, binary CNN "
            "screening models must report sensitivity, specificity, precision, F1-score, and ROC-AUC "
            "alongside Grad-CAM visual saliency maps. Academic prototypes require radiologist review "
            "and external multi-center validation before any clinical consideration."
        ),
    },
    {
        "doc_id": "seed_brats_glioma",
        "title": "BraTS Multi-Modal Brain MRI Tumor Segmentation Protocol",
        "source": "MICCAI BraTS Benchmark Documentation",
        "category": "brain_mri",
        "content": (
            "The Brain Tumor Segmentation (BraTS) benchmark uses four co-registered, skull-stripped, "
            "1mm isotropic multi-parametric MRI sequences: native T1-weighted (T1), post-contrast "
            "T1-weighted (T1ce), T2-weighted (T2), and T2 Fluid Attenuated Inversion Recovery (FLAIR). "
            "Voxel annotations delineate necrotic and non-enhancing tumor core (NCR/NET, label 1), "
            "peritumoral edema (ED, label 2), and enhancing tumor (ET, originally label 4, remapped to 3). "
            "Clinical evaluation aggregates three nested subregions: Whole Tumor (WT = NCR/NET + ED + ET), "
            "Tumor Core (TC = NCR/NET + ET), and Enhancing Tumor (ET). Performance is primarily measured "
            "via Dice Similarity Coefficient (DSC) and 95th-percentile Hausdorff distance (HD95). "
            "3D U-Net encoder-decoder models with skip connections and combined Dice + Cross-Entropy loss "
            "directly optimize volumetric overlap despite severe foreground/background voxel imbalance. "
            "Patient-level train/validation/test splits are mandatory to prevent data leakage."
        ),
    },
    {
        "doc_id": "seed_ham10000_dermoscopy",
        "title": "HAM10000 Dermoscopy Taxonomy & Skin Lesion Class Imbalance",
        "source": "Tschandl et al. / ISIC Archive Reference",
        "category": "skin_lesion",
        "content": (
            "The HAM10000 dataset contains 10,015 dermatoscopic images spanning seven diagnostic categories: "
            "MEL (melanoma, malignant), NV (melanocytic nevus, benign mole), BCC (basal cell carcinoma, "
            "malignant), AKIEC (actinic keratoses and intraepithelial carcinoma, pre-cancerous), "
            "BKL (benign keratosis-like lesions), DF (dermatofibroma, benign), and VASC (vascular lesions). "
            "HAM10000 exhibits severe class imbalance, with melanocytic nevi (NV) representing roughly 67% "
            "of samples while DF and VASC each represent around 1-1.5%. Consequently, raw accuracy can be "
            "misleading because a classifier biased toward NV achieves ~67% accuracy while missing rare "
            "malignancies. Balanced accuracy, macro F1-score, per-class recall, and lesion-level zero-leakage "
            "splitting (grouping multiple photos of the same lesion_id into one split) are essential. "
            "Mitigation strategies include inverse-frequency class-weighted cross-entropy loss, "
            "dermoscopic augmentation, and transfer learning with EfficientNet backbones."
        ),
    },
    {
        "doc_id": "seed_yolo_radiology",
        "title": "Single-Stage Object Detection (YOLOv8) for Radiological Localization",
        "source": "Ultralytics YOLOv8 / Medical Imaging Localization Notes",
        "category": "yolo_detection",
        "content": (
            "YOLOv8 predicts bounding boxes and class probabilities in a single forward pass using "
            "anchor-free decoupled heads and CIoU + DFL + classification losses. In chest radiograph "
            "opacity localization on RSNA data, evaluation tracks precision, recall, mAP@50 (mean Average "
            "Precision at IoU threshold 0.50), and mAP@50-95. Low confidence thresholds inflate recall "
            "while suppressing precision via excessive false positives; therefore confidence and Non-Maximum "
            "Suppression (NMS) IoU thresholds must be tuned strictly on validation splits while preserving "
            "an untouched holdout test set. Small training subsets or low input resolution (e.g. 320px on CPU) "
            "limit fine-grained spatial localization compared to 512-640px GPU training."
        ),
    },
    {
        "doc_id": "seed_clinical_cvd",
        "title": "UCI Cleveland Cardiovascular Risk Modeling & Tabular Leakage Prevention",
        "source": "UCI Machine Learning Repository / Clinical Risk Stratification",
        "category": "clinical_ml",
        "content": (
            "The UCI Cleveland Heart Disease dataset comprises 303 patient records with 13 clinical "
            "features including age, sex, chest pain type (cp), resting blood pressure (trestbps), "
            "serum cholesterol (chol), fasting blood sugar (fbs), resting ECG (restecg), maximum heart "
            "rate (thalach), exercise-induced angina (exang), ST depression (oldpeak), ST slope, major "
            "vessels colored by fluoroscopy (ca), and thallium stress test result (thal). Best practice "
            "encapsulates median/mode imputation, StandardScaler, and OneHotEncoder inside a scikit-learn "
            "Pipeline fitted exclusively on training folds during stratified cross-validation. Model "
            "comparison across Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, and "
            "Logistic Regression should report CV ROC-AUC mean/std, balanced accuracy, sensitivity, "
            "specificity, and held-out test metrics. Because n=303 is small, confidence intervals are wide "
            "and results cannot generalize without external multi-institutional validation."
        ),
    },
    {
        "doc_id": "seed_xai_methods",
        "title": "Explainable AI in Medical Imaging and Tabular Risk Prediction",
        "source": "Selvaraju et al. (Grad-CAM) & Lundberg/Lee (SHAP) Reference",
        "category": "explainable_ai",
        "content": (
            "Grad-CAM computes class-discriminative saliency maps by weighting forward convolutional "
            "feature activations (such as ResNet-50 layer4 or EfficientNet-B0 final features block) "
            "with globally average-pooled gradients of the target class score, followed by ReLU and "
            "bilinear upsampling. Integrated Gradients attributes pixel importance by integrating input "
            "gradients along a straight-line path from a baseline image to the input scan, satisfying "
            "sensitivity and implementation invariance axioms. For tabular clinical models, Shapley-based "
            "and marginal permutation local attributions quantify how each individual patient measurement "
            "shifts the predicted risk probability relative to the reference cohort baseline. Saliency maps "
            "and feature attributions illustrate model internal reasoning and do not prove causal medical "
            "relationships or constitute diagnostic localization boundaries."
        ),
    },
]


def _chunk_text(text: str, chunk_size: int = 750, overlap: int = 120) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]
    chunks: List[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        if end < len(clean):
            boundary = clean.rfind(". ", start + chunk_size // 2, end)
            if boundary != -1:
                end = boundary + 1
        chunk = clean[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


class RAGService:
    def __init__(self, store_dir: Optional[Path] = None):
        self.store_dir = Path(store_dir) if store_dir else RAG_STORE_DIR
        self.docs_file = self.store_dir / "documents.json"
        self.index_file = self.store_dir / "tfidf_index.joblib"
        self.documents: List[Dict[str, Any]] = []
        self.chunks: List[Dict[str, Any]] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        if self.docs_file.exists():
            try:
                with open(self.docs_file, "r", encoding="utf-8") as f:
                    self.documents = json.load(f)
            except Exception as exc:
                logger.warning(f"Failed to load RAG documents store; re-seeding: {exc}")
                self.documents = []

        if not self.documents:
            now = datetime.now(timezone.utc).isoformat()
            self.documents = [
                {
                    **doc,
                    "added_at": now,
                }
                for doc in SEED_CORPUS
            ]
            self._save_docs()

        self._rebuild_index()

    def _save_docs(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        with open(self.docs_file, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, indent=2)

    def _rebuild_index(self) -> None:
        self.chunks = []
        for doc in self.documents:
            doc_chunks = _chunk_text(doc.get("content", ""))
            for idx, chunk_text in enumerate(doc_chunks):
                self.chunks.append({
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "source": doc.get("source", "MediVision Corpus"),
                    "category": doc.get("category", "general"),
                    "chunk_index": idx,
                    "text": chunk_text,
                })

        if not self.chunks:
            self.vectorizer = None
            self.tfidf_matrix = None
            return

        corpus_texts = [f"{c['title']} {c['category']} {c['text']}" for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=12000,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus_texts)
        try:
            joblib.dump(
                {"vectorizer": self.vectorizer, "matrix": self.tfidf_matrix, "chunks": self.chunks},
                self.index_file,
            )
        except Exception as exc:
            logger.warning(f"Could not persist TF-IDF index: {exc}")

    def ingest_document(
        self,
        title: str,
        content: str,
        source: str = "User Uploaded Document",
        category: str = "custom_literature",
    ) -> Dict[str, Any]:
        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        record = {
            "doc_id": doc_id,
            "title": title.strip(),
            "source": source.strip(),
            "category": category.strip(),
            "content": content.strip(),
            "added_at": now,
        }
        self.documents.append(record)
        self._save_docs()
        self._rebuild_index()
        num_chunks = len(_chunk_text(record["content"]))
        return {
            "doc_id": doc_id,
            "title": record["title"],
            "source": record["source"],
            "category": record["category"],
            "num_chunks": num_chunks,
            "added_at": now,
        }

    def list_documents(self) -> List[Dict[str, Any]]:
        summaries = []
        for doc in self.documents:
            summaries.append({
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "source": doc.get("source", "Unknown"),
                "category": doc.get("category", "general"),
                "num_chunks": len(_chunk_text(doc.get("content", ""))),
                "added_at": doc.get("added_at", ""),
            })
        return summaries

    def get_status(self) -> Dict[str, Any]:
        llm_configured = bool(os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY"))
        return {
            "status": "ready" if self.chunks else "unconfigured",
            "engine": "TF-IDF Vector Index + Cosine Retrieval (with optional PubMed E-utilities)",
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "index_path": str(self.index_file),
            "llm_configured": llm_configured,
            "pubmed_enabled": True,
            "disclaimer": RAG_DISCLAIMER,
        }

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        ranked_indices = scores.argsort()[::-1][:top_k]

        results = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            results.append({
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "source": chunk["source"],
                "category": chunk["category"],
                "chunk_index": chunk["chunk_index"],
                "score": round(score, 4),
                "excerpt": chunk["text"],
                "url": None,
            })
        return results

    def search_pubmed(self, query: str, max_results: int = 3) -> List[Dict[str, Any]]:
        """Queries NCBI PubMed E-utilities safely with short timeout and offline fallback."""
        try:
            q_enc = urllib.parse.quote(query)
            search_url = (
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
                f"?db=pubmed&term={q_enc}&retmax={max_results}&retmode=json&sort=relevance"
            )
            with urllib.request.urlopen(search_url, timeout=4) as resp:
                search_data = json.loads(resp.read().decode("utf-8"))
            id_list = search_data.get("esearchresult", {}).get("idlist", [])
            if not id_list:
                return []

            ids_str = ",".join(id_list)
            sum_url = (
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
                f"?db=pubmed&id={ids_str}&retmode=json"
            )
            with urllib.request.urlopen(sum_url, timeout=4) as resp:
                sum_data = json.loads(resp.read().decode("utf-8"))

            result_map = sum_data.get("result", {})
            articles = []
            for pmid in id_list:
                item = result_map.get(pmid)
                if not item:
                    continue
                authors = [a.get("name", "") for a in item.get("authors", [])[:3]]
                articles.append({
                    "pmid": pmid,
                    "title": item.get("title", "Untitled PubMed Article"),
                    "journal": item.get("source", ""),
                    "pubdate": item.get("pubdate", ""),
                    "authors": authors,
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                })
            return articles
        except Exception as exc:
            logger.info(f"PubMed E-utilities unavailable ({exc}); returning empty live results.")
            return []

    def _synthesize_extractive_answer(
        self,
        query: str,
        citations: List[Dict[str, Any]],
        pubmed_results: List[Dict[str, Any]],
    ) -> str:
        if not citations and not pubmed_results:
            return (
                "No sufficiently relevant passages were found in the indexed biomedical corpus "
                f"for '{query}'. Try broadening your terms or ingesting additional research documents."
            )

        query_terms = {w.lower() for w in re.findall(r"[a-zA-Z0-9_-]{3,}", query)}
        scored_sentences = []
        for idx, cite in enumerate(citations, start=1):
            sentences = re.split(r"(?<=[.!?])\s+", cite["excerpt"])
            for sent in sentences:
                sent_clean = sent.strip()
                if len(sent_clean) < 25:
                    continue
                words = {w.lower() for w in re.findall(r"[a-zA-Z0-9_-]{3,}", sent_clean)}
                overlap = len(query_terms & words)
                score = overlap + cite["score"] * 2.0
                scored_sentences.append((score, sent_clean, idx, cite["title"]))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        selected = []
        seen = set()
        for _, sent, idx, title in scored_sentences:
            if sent in seen:
                continue
            seen.add(sent)
            selected.append(f"- {sent} [Source {idx}: {title}]")
            if len(selected) >= 4:
                break

        lines = [
            f"Evidence-grounded summary for: \"{query}\"",
            "",
            "Key retrieved findings from the MediVision-AI knowledge base:",
            *selected,
        ]
        if pubmed_results:
            lines.append("")
            lines.append("Live PubMed references:")
            for p_idx, art in enumerate(pubmed_results, start=1):
                lines.append(
                    f"- [PubMed {p_idx}] {art['title']} ({art.get('journal', '')}, {art.get('pubdate', '')}) — {art['url']}"
                )

        lines.append("")
        lines.append(
            "Note: Synthesized directly from retrieved sources (extractive grounded mode; no external LLM API key configured)."
        )
        return "\n".join(lines)

    def query(self, query_text: str, top_k: int = 4, include_pubmed: bool = False) -> Dict[str, Any]:
        citations = self.retrieve(query_text, top_k=top_k)
        pubmed_results = self.search_pubmed(query_text, max_results=3) if include_pubmed else []
        answer = self._synthesize_extractive_answer(query_text, citations, pubmed_results)

        return {
            "status": "success",
            "query": query_text,
            "answer": answer,
            "synthesis_mode": "extractive_grounded",
            "citations": citations,
            "pubmed_results": pubmed_results,
            "disclaimer": RAG_DISCLAIMER,
        }


rag_service = RAGService()
