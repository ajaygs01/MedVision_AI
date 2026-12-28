import logging
from typing import Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.auth_deps import get_optional_current_user
from app.schemas.rag import (
    RAGDocumentSummary,
    RAGIngestTextRequest,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGStatusResponse,
)
from app.services.rag import rag_service

logger = logging.getLogger("medivision.api.rag")
router = APIRouter(prefix="/rag", tags=["Medical Research Assistant (RAG)"])


@router.get("/status", response_model=RAGStatusResponse, summary="Get RAG Assistant Status")
async def get_rag_status():
    return RAGStatusResponse(**rag_service.get_status())


@router.get("/documents", response_model=list[RAGDocumentSummary], summary="List Indexed Medical Documents")
async def list_rag_documents():
    return [RAGDocumentSummary(**d) for d in rag_service.list_documents()]


@router.post("/query", response_model=RAGQueryResponse, summary="Query Biomedical RAG Assistant")
async def query_rag_assistant(
    payload: RAGQueryRequest,
    current_user: Optional[dict] = Depends(get_optional_current_user),
):
    result = rag_service.query(
        query_text=payload.query,
        top_k=payload.top_k,
        include_pubmed=payload.include_pubmed,
    )
    if current_user:
        try:
            from app.db.mongodb import save_prediction_record
            await save_prediction_record({
                "modality": "rag_assistant",
                "analysis_type": "rag_assistant",
                "model_name": "Medical Research Assistant (RAG)",
                "model_version": "tfidf-rag-v1",
                "filename": f"query_{current_user['id'][:6]}.txt",
                "file_type": "text_query",
                "prediction": payload.query[:120],
                "confidence": None,
                "status": "success",
                "user_id": current_user["id"],
                "user_role": current_user["role"],
                "disclaimer": result.get("disclaimer"),
            })
        except Exception as exc:
            logger.warning(f"Could not log RAG query history: {exc}")
    return RAGQueryResponse(**result)


@router.post("/ingest", response_model=RAGDocumentSummary, summary="Ingest Text Research Document")
async def ingest_rag_document(payload: RAGIngestTextRequest):
    summary = rag_service.ingest_document(
        title=payload.title,
        content=payload.content,
        source=payload.source,
        category=payload.category,
    )
    return RAGDocumentSummary(**summary)


@router.post("/ingest-file", response_model=RAGDocumentSummary, summary="Upload and Ingest Research Document File")
async def ingest_rag_file(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    category: str = Form(default="custom_literature"),
):
    if not file or not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided.")

    ext = file.filename.split(".")[-1].lower() if "." in file.filename else ""
    if ext not in {"txt", "md", "csv", "json", "pdf"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported format '.{ext}'. Supported: .txt, .md, .csv, .json, .pdf (requires pypdf).",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    if ext == "pdf":
        try:
            import io
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except ImportError:
            raise HTTPException(
                status_code=status.HTTP_501_NOT_IMPLEMENTED,
                detail="PDF extraction requires 'pypdf'. Upload .txt/.md or install pypdf.",
            )
        except Exception as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid PDF: {exc}")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1", errors="ignore")

    if len(text.strip()) < 20:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Extracted text is too short (min 20 chars).")

    doc_title = title.strip() or file.filename
    summary = rag_service.ingest_document(
        title=doc_title,
        content=text,
        source=f"Uploaded File: {file.filename}",
        category=category,
    )
    return RAGDocumentSummary(**summary)


@router.get("/pubmed", summary="Search Live PubMed Literature")
async def search_pubmed_endpoint(query: str, max_results: int = 5):
    if not query or len(query.strip()) < 2:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Query must be at least 2 characters.")
    capped = max(1, min(10, max_results))
    articles = rag_service.search_pubmed(query.strip(), max_results=capped)
    return {
        "query": query.strip(),
        "count": len(articles),
        "results": articles,
        "status": "success" if articles else "unavailable_or_no_matches",
    }
