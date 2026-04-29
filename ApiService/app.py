from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ApiService.review_service import (
    get_manual_review_candidate,
    get_pipeline_action_status,
    get_pipeline_status,
    import_ready_candidates_to_kb,
    list_review_candidates,
    record_pipeline_run,
    review_summary,
    save_manual_action,
)
from ApiService.schemas import (
    AskRequest,
    AskResponse,
    ErrorResponse,
    ImportReadyRequest,
    LlmReviewRunRequest,
    ManualActionRequest,
    ManualActionResponse,
    SourceSyncRequest,
    normalize_answer_payload,
)
from KnowledgeBase.UpdatePipeline.source_sync import sync_candidates_from_source_indexes
from KnowledgeBase.UpdatePipeline.update_pipeline import run_daily_update
from QaService.qa_service import QaService
from RagService.config import ROOT


FRONTEND_DIR = ROOT / "Frontend"


@lru_cache(maxsize=4)
def get_qa_service(use_vector: bool = True, use_rerank: bool = True) -> QaService:
    return QaService(use_vector=use_vector, use_rerank=use_rerank)


def should_record_source_sync_run(result: dict[str, Any]) -> bool:
    if int(result.get("candidate_count") or 0) <= 0:
        return False
    refresh = result.get("refresh") or {}
    source_count = int(refresh.get("source_count") or 0)
    error_count = int(refresh.get("error_count") or 0)
    return not (source_count > 0 and error_count >= source_count)


def create_app() -> FastAPI:
    app = FastAPI(
        title="深圳交规助手 API",
        version="0.1.0",
        description="Official-source Shenzhen traffic law RAG assistant.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    if FRONTEND_DIR.exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend is not available.")
        return FileResponse(index_path)

    @app.get("/review", include_in_schema=False)
    def review_page() -> FileResponse:
        review_path = FRONTEND_DIR / "review.html"
        if not review_path.exists():
            raise HTTPException(status_code=404, detail="Review frontend is not available.")
        return FileResponse(review_path)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/ask",
        response_model=AskResponse,
        responses={500: {"model": ErrorResponse}},
    )
    def ask(request: AskRequest) -> AskResponse:
        try:
            service = get_qa_service(use_vector=request.use_vector, use_rerank=request.use_rerank)
            result = service.answer(request.question.strip(), top_k=request.top_k)
            return normalize_answer_payload(result.to_json())
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/review/candidates")
    def review_candidates(view: str = "manual", include_processed: bool = False) -> dict[str, Any]:
        candidates = list_review_candidates(view=view, include_processed=include_processed)
        return {"summary": review_summary(), "view": view, "candidates": candidates}

    @app.get("/review/pipeline-status")
    def pipeline_status() -> dict[str, Any]:
        return get_pipeline_status()

    @app.post("/review/sync-sources")
    def sync_sources(request: SourceSyncRequest | None = None) -> dict[str, Any]:
        request = request or SourceSyncRequest()
        status = get_pipeline_action_status("sync_sources")
        if not status["can_run"]:
            raise HTTPException(status_code=429, detail=status["message"])
        try:
            result = sync_candidates_from_source_indexes(
                refresh_indexes=request.refresh_indexes,
                max_items=request.max_items,
                max_sources=request.max_sources,
                max_items_per_source=request.max_items_per_source,
                recent_days=request.recent_days,
                exclude_existing_kb=request.exclude_existing_kb,
            )
            cooldown_recorded = should_record_source_sync_run(result)
            if cooldown_recorded:
                record_pipeline_run("sync_sources", result)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {
            "summary": review_summary(),
            "pipeline": get_pipeline_status(),
            "cooldown_recorded": cooldown_recorded,
            "sync": result,
        }

    @app.post("/review/run-llm-review")
    def run_llm_review(request: LlmReviewRunRequest | None = None) -> dict[str, Any]:
        request = request or LlmReviewRunRequest()
        status = get_pipeline_action_status("llm_review")
        if not status["can_run"]:
            raise HTTPException(status_code=429, detail=status["message"])
        try:
            result = run_daily_update(use_llm=True, max_candidates=request.max_candidates)
            record_pipeline_run("llm_review", result.to_json())
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"summary": review_summary(), "pipeline": get_pipeline_status(), "review": result.to_json()}

    @app.post("/review/import-ready")
    def import_ready(request: ImportReadyRequest | None = None) -> dict[str, Any]:
        request = request or ImportReadyRequest()
        vector_mode = request.vector_mode
        if request.build_vector is not None:
            vector_mode = "incremental" if request.build_vector else "skip"
        try:
            result = import_ready_candidates_to_kb(vector_mode=vector_mode)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return {"summary": review_summary(), "import_result": asdict(result)}

    @app.get("/review/candidates/{candidate_id}")
    def review_candidate_detail(candidate_id: str) -> dict[str, Any]:
        candidate = get_manual_review_candidate(candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Candidate not found.")
        return candidate

    @app.post("/review/candidates/{candidate_id}/{action}", response_model=ManualActionResponse)
    def manual_action(candidate_id: str, action: str, request: ManualActionRequest) -> ManualActionResponse:
        if action not in {"approve", "reject", "quarantine"}:
            raise HTTPException(status_code=400, detail="Unsupported action.")
        try:
            result = save_manual_action(
                candidate_id=candidate_id,
                action=action,
                reviewer=request.reviewer,
                note=request.note,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Candidate not found.") from exc
        return ManualActionResponse(candidate_id=result.candidate_id, action=result.action, path=result.path)

    return app


app = create_app()


__all__ = ["app", "create_app"]
