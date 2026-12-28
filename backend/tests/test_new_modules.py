import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_rag_status_and_documents(client):
    res = client.get("/api/rag/status")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ready"
    assert data["total_documents"] >= 6
    assert data["total_chunks"] >= 6

    docs_res = client.get("/api/rag/documents")
    assert docs_res.status_code == 200
    assert isinstance(docs_res.json(), list)
    assert len(docs_res.json()) >= 6


def test_rag_query_grounded(client):
    res = client.post(
        "/api/rag/query",
        json={"query": "How does BraTS evaluate Whole Tumor and Enhancing Tumor Dice?", "top_k": 3, "include_pubmed": False},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["synthesis_mode"] == "extractive_grounded"
    assert len(data["citations"]) >= 1
    assert "BraTS" in data["answer"] or "Tumor" in data["answer"]


def test_evaluation_summary_and_plots(client):
    res = client.get("/api/evaluation/summary")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["modules"]["clinical_ml"]["available"] is True
    assert data["modules"]["chest_xray"]["available"] is True
    assert data["modules"]["brain_mri"]["available"] is True
    assert data["modules"]["yolo_detection"]["available"] is True
    assert data["modules"]["skin_lesion"]["available"] is True

    plots = data["available_plots"]
    assert "clinical_ml_cm" in plots
    assert "chest_xray_roc" in plots

    plot_res = client.get(plots["clinical_ml_cm"])
    assert plot_res.status_code == 200
    assert plot_res.headers["content-type"].startswith("image/")


def test_system_diagnostics_no_secrets(client):
    # Diagnostics endpoint is now strictly ADMIN-protected (401 unauthenticated)
    res = client.get("/api/system/diagnostics")
    assert res.status_code == 401


def test_xai_status_and_clinical_explain(client):
    st = client.get("/api/xai/status")
    assert st.status_code == 200
    st_data = st.json()
    assert st_data["gradcam_ready"] is True
    assert len(st_data["supported_methods"]) >= 1

    payload = {
        "age": 63,
        "sex": 1,
        "cp": 4,
        "trestbps": 150,
        "chol": 280,
        "fbs": 0,
        "restecg": 2,
        "thalach": 118,
        "exang": 1,
        "oldpeak": 2.4,
        "slope": 2,
        "ca": 2,
        "thal": 7,
    }
    res = client.post("/api/xai/clinical/explain", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert len(data["attributions"]) == 13
    assert "predicted_probability" in data
