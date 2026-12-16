import time
import uuid
from fastapi.testclient import TestClient
from sqlalchemy import text
from api.server import app
from db.connection import SessionLocal, set_search_path
from db.dataset_repository import DatasetRepository
import io

def test_live_csv_upload_and_status(models_on, tmp_path, monkeypatch):
    monkeypatch.setattr("api.editor_routes.UPLOAD_DIR", tmp_path)
    client = TestClient(app)
    dataset_id = f"test_live_csv_{uuid.uuid4().hex[:8]}"
    with SessionLocal() as db:
        ds = DatasetRepository.create_dataset(
            db, name="Live CSV E2E", dataset_id=dataset_id, pipeline_type="live"
        )

    try:
        csv_content = (
            "id,title,description,body,section,subsection,date,page_views,unique_users\n"
            "live_test_art_001,Breaking AI News,Summary of AI news,Full article body text about AI,technology,ai,2026-11-20T10:00:00Z,500,300\n"
            "live_test_art_002,Global Market Updates,Stock markets rise,Markets rise across Asia,business,markets,2026-11-20T11:00:00Z,800,450\n"
        )
        file_bytes = io.BytesIO(csv_content.encode("utf-8"))

        response = client.post(
            f"/api/db/upload-live-csv?dataset={dataset_id}&batch_size=64",
            files={"file": ("test_articles.csv", file_bytes, "text/csv")}
        )

        assert response.status_code == 200, f"Upload failed: {response.text}"
        data = response.json()
        assert "job_id" in data
        assert data["status"] == "processing"
        assert data["pipeline_type"] == "live"
        job_id = data["job_id"]

        poll_res = client.get(f"/api/db/jobs/{job_id}?dataset={dataset_id}")
        assert poll_res.status_code == 200, f"Poll failed: {poll_res.text}"
        assert poll_res.json()["id"] == job_id

        fallback_res = client.get(f"/api/db/jobs/{job_id}")
        assert fallback_res.status_code == 200, f"Fallback poll failed: {fallback_res.text}"
        assert fallback_res.json()["id"] == job_id

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status = client.get(f"/api/db/jobs/{job_id}?dataset={dataset_id}")
            assert status.status_code == 200, status.text
            if status.json()["status"] not in {"pending", "processing"}:
                break
            time.sleep(.1)
        assert status.json()["status"] == "completed", status.text
        with SessionLocal() as db:
            set_search_path(db, ds["schema_name"])
            assert db.scalar(text("""
                SELECT count(*) FROM articles WHERE embedding IS NOT NULL
                AND entity_extraction_status IS NULL AND entity_signal_version IS NULL
            """)) == 2
            assert db.scalar(text("SELECT count(*) FROM article_entities")) == 0
    finally:
        with SessionLocal() as db:
            DatasetRepository.delete_dataset(db, dataset_id)
            db.execute(text("DELETE FROM public.execution_records WHERE dataset_id=:dataset_id"), {"dataset_id": dataset_id})
            db.commit()
