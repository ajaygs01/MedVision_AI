from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000, description="Biomedical research question")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of retrieved evidence chunks")
    include_pubmed: bool = Field(default=False, description="Attempt live PubMed E-utilities retrieval")


class RAGSourceCitation(BaseModel):
    doc_id: str
    title: str
    source: str
    category: str
    chunk_index: int
    score: float
    excerpt: str
    url: Optional[str] = None


class RAGQueryResponse(BaseModel):
    status: str = "success"
    query: str
    answer: str
    synthesis_mode: str = Field(
        description="'llm_grounded' if external LLM configured, or 'extractive_grounded' using retrieved evidence"
    )
    citations: List[RAGSourceCitation] = Field(default_factory=list)
    pubmed_results: List[Dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = (
        "Academic medical literature assistant grounded in retrieved research documents. "
        "Not a substitute for clinical judgment, peer-reviewed guidelines, or medical advice."
    )


class RAGIngestTextRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=250)
    content: str = Field(..., min_length=20, max_length=100000)
    source: str = Field(default="User Uploaded Research Note", max_length=200)
    category: str = Field(default="custom_literature", max_length=100)


class RAGDocumentSummary(BaseModel):
    doc_id: str
    title: str
    source: str
    category: str
    num_chunks: int
    added_at: str


class RAGStatusResponse(BaseModel):
    status: str
    engine: str
    total_documents: int
    total_chunks: int
    index_path: str
    llm_configured: bool
    pubmed_enabled: bool
    disclaimer: str
