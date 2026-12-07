"""Local FastAPI service for the React feedback intelligence dashboard."""

from __future__ import annotations

import json
import hashlib
import os
import math
import csv
import io
import hmac
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.database.repository import create_user, delete_document, get_user_by_email, list_documents, list_feedback, save
from backend.nlp.topics import discover_topics
from backend.nlp.language import NAMES
from backend.nlp.multilingual_sentiment import MODEL_ID as MULTILINGUAL_SENTIMENT_MODEL, SUPPORTED_LANGUAGES as MULTILINGUAL_SENTIMENT_LANGUAGES
from backend.nlp.translation import SUPPORTED_LANGUAGES as TRANSLATION_LANGUAGES
from backend.services.analyzer import analyze_feedback
from backend.services.auth import ensure_auth_secret, hash_password, issue_session, read_session, verify_password
from backend.services.insights import summarize_records
from backend.services.rag import answer_question, ingest_document


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
METRICS_PATH = PROJECT_ROOT / "reports" / "baseline_metrics.json"
REVIEW_METRICS_PATH = PROJECT_ROOT / "reports" / "review_model_comparison.json"

app = FastAPI(title="Feedback Intelligence API", version="1.0.0")
cors_origins = [origin.strip().rstrip("/") for origin in
                os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
                if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.middleware("http")
async def require_api_token(request: Request, call_next):
    required_token = os.getenv("APP_API_TOKEN", "").strip()
    path = request.url.path
    public_paths = {"/api/health", "/api/auth/status", "/api/auth/signup", "/api/auth/login",
                    "/docs", "/openapi.json", "/redoc"}
    accounts_required = os.getenv("AUTH_REQUIRED", "true").strip().lower() not in {"0", "false", "no", "off"}
    if (request.method == "OPTIONS" or path in public_paths
            or not path.startswith("/api/")):
        return await call_next(request)
    supplied = request.headers.get("Authorization", "")
    scheme, _, value = supplied.partition(" ")
    user = read_session(value) if scheme.lower() == "bearer" and value else None
    shared_token_valid = bool(required_token and scheme.lower() == "bearer" and value
                              and hmac.compare_digest(value, required_token))
    if not user and not shared_token_valid and (accounts_required or required_token):
        headers = {"WWW-Authenticate": "Bearer"}
        origin = request.headers.get("Origin", "").rstrip("/")
        if origin in cors_origins:
            headers.update({"Access-Control-Allow-Origin": origin, "Vary": "Origin"})
        return JSONResponse({"detail": "A valid bearer token is required."}, status_code=401,
                            headers=headers)
    request.state.user = user or ({"display_name": "Workspace administrator", "email": ""}
                                  if shared_token_valid else None)
    return await call_next(request)


class AnalyzeRequest(BaseModel):
    feedback_text: str = Field(min_length=1, max_length=10_000)
    feedback_id: str | None = Field(default=None, max_length=200)
    product: str | None = Field(default=None, max_length=200)
    language: str | None = Field(default=None, max_length=8)
    translate: bool = False
    correct: bool = True
    multilingual_sentiment: bool = False


class BatchRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=1000)
    text_column: str = Field(min_length=1, max_length=200)
    id_column: str | None = None
    product_column: str | None = None
    translate: bool = False
    correct: bool = True
    multilingual_sentiment: bool = False


class DocumentUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content: str = Field(min_length=1, max_length=300_000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)
    top_k: int = Field(default=6, ge=1, le=10)


class SignupRequest(BaseModel):
    display_name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=10, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=1, max_length=128)


def _filtered_records(start_date: date | None = None, end_date: date | None = None,
                      product: str | None = None) -> list[dict[str, Any]]:
    records = list_feedback(limit=1000)
    if product:
        records = [row for row in records if row.get("product") == product]
    if start_date or end_date:
        filtered = []
        for row in records:
            try:
                row_date = date.fromisoformat(str(row.get("created_at", ""))[:10])
            except ValueError:
                continue
            if start_date and row_date < start_date:
                continue
            if end_date and row_date > end_date:
                continue
            filtered.append(row)
        records = filtered
    return records


def _public_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("id"), "feedback_id": row.get("source_id"),
        "feedback_text": row.get("feedback_text"), "product": row.get("product"),
        "original_text": row.get("original_text"),
        "normalized_text": row.get("normalized_text"),
        "corrected_text": row.get("corrected_text"),
        "raw_text_status": row.get("raw_text_status", "legacy_normalized_only"),
        "corrections": row.get("corrections", []),
        "correction_status": row.get("correction_status", "not_run_legacy"),
        "emoji_signals": row.get("emoji_signals", {}),
        "language": row.get("detected_language") or "unknown",
        "sentiment": row.get("sentiment") or "unavailable",
        "confidence": row.get("sentiment_confidence"), "created_at": row.get("created_at"),
        "keywords": row.get("keywords", []), "aspects": row.get("aspects", []),
        "complaint_analysis": row.get("complaint_analysis", {}),
        "analysis_metadata": row.get("analysis_metadata", {}),
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "feedback-intelligence"}


@app.get("/api/capabilities")
def capabilities() -> dict[str, Any]:
    import importlib.util

    language_model = Path(os.getenv("LANGUAGE_MODEL_PATH", str(PROJECT_ROOT / "models" / "lid.176.ftz")))
    model_present = language_model.is_file()
    dependency_present = importlib.util.find_spec("fasttext") is not None
    ready = model_present and dependency_present
    return {
        "language_detection": {
            "status": "fasttext_ready" if ready else "script_and_langdetect",
            "languages": 176 if ready else None,
            "model": "fastText lid.176.ftz" if ready else None,
            "known_language_codes": len(NAMES),
            "note": ("176-language identification is ready; it does not guarantee sentiment coverage." if ready else
                     "176-language identification requires both the optional fasttext-wheel package and lid.176.ftz model file; identification does not guarantee sentiment coverage."),
        },
        "sentiment": {
            "direct_multilingual_languages": sorted(MULTILINGUAL_SENTIMENT_LANGUAGES),
            "candidate_model": MULTILINGUAL_SENTIMENT_MODEL,
            "candidate_opt_in": True,
            "translation_languages": sorted(TRANSLATION_LANGUAGES),
            "note": "Direct multilingual checkpoint performance has not been evaluated on this project's feedback data. Translation estimates are separate from direct predictions.",
        },
    }


@app.get("/api/auth/status")
def auth_status() -> dict[str, Any]:
    shared_token_enabled = bool(os.getenv("APP_API_TOKEN", "").strip())
    accounts_required = os.getenv("AUTH_REQUIRED", "true").strip().lower() not in {"0", "false", "no", "off"}
    return {"required": accounts_required or shared_token_enabled,
            "mode": "accounts" if accounts_required else "shared_token" if shared_token_enabled else "open",
            "shared_token_enabled": shared_token_enabled,
            "note": "Create an account or sign in to access the feedback workspace." if accounts_required
            else "This workspace is configured without account sign-in."}


def _account_response(user: dict[str, Any]) -> dict[str, Any]:
    try:
        token = issue_session(user)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"access_token": token, "token_type": "Bearer", "expires_in": 43200,
            "user": {"id": int(user["id"]), "email": user["email"],
                     "display_name": user["display_name"]}}


@app.post("/api/auth/signup")
def signup(request: SignupRequest) -> dict[str, Any]:
    email = request.email.strip().casefold()
    display_name = request.display_name.strip()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if len(display_name) < 2:
        raise HTTPException(status_code=422, detail="Enter your name (at least 2 characters).")
    try:
        ensure_auth_secret()
        user = create_user(email, display_name, hash_password(request.password))
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=503, detail="Account storage is unavailable.") from exc
    if user is None:
        raise HTTPException(status_code=409, detail="An account with this email already exists. Sign in instead.")
    return _account_response(user)


@app.post("/api/auth/login")
def login(request: LoginRequest) -> dict[str, Any]:
    email = request.email.strip().casefold()
    try:
        user = get_user_by_email(email)
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=503, detail="Account storage is unavailable.") from exc
    if not user or not verify_password(request.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    return _account_response(user)


@app.get("/api/auth/verify")
def verify_auth(request: Request) -> dict[str, Any]:
    user = getattr(request.state, "user", None)
    required = (os.getenv("AUTH_REQUIRED", "true").strip().lower() not in {"0", "false", "no", "off"}
                or bool(os.getenv("APP_API_TOKEN", "").strip()))
    if user is None and required:
        raise HTTPException(status_code=401, detail="Please sign in again.")
    return {"authenticated": True, "required": required, "user": user}


@app.get("/api/monitoring")
def monitoring() -> dict[str, Any]:
    records = list_feedback(limit=1000)
    traced = [row.get("analysis_metadata", {}) for row in records
              if row.get("analysis_metadata", {}).get("trace_version")]
    latencies = sorted(float(item.get("latency_ms", 0)) for item in traced if item.get("latency_ms") is not None)
    statuses: Counter = Counter()
    models: Counter = Counter()
    for item in traced:
        statuses.update(item.get("statuses", {}))
        models.update(item.get("model_ids", {}).values())

    def percentile(percent: float) -> float | None:
        if not latencies:
            return None
        index = max(0, math.ceil(percent * len(latencies)) - 1)
        return round(latencies[index], 2)

    return {
        "stored_records": len(records), "traced_records": len(traced),
        "trace_coverage": round(len(traced) / len(records), 4) if records else 0.0,
        "fallback_records": sum(bool(item.get("fallback_used")) for item in traced),
        "latency_ms": {"mean": round(sum(latencies) / len(latencies), 2) if latencies else None,
                       "p50": percentile(0.50), "p95": percentile(0.95)},
        "component_statuses": dict(statuses), "model_ids": dict(models),
        "note": "Aggregates the most recent 1,000 records; no feedback text is returned. Historical records without traces are excluded from trace metrics.",
    }


@app.get("/api/documents")
def documents() -> dict[str, Any]:
    rows = list_documents()
    return {"total": len(rows), "documents": rows}


@app.post("/api/documents")
def upload_document(request: DocumentUploadRequest) -> dict[str, Any]:
    try:
        existing = list_documents()
        safe_filename = request.filename.replace("\\", "/").rsplit("/", 1)[-1]
        duplicate = any(row.get("sha256") == hashlib.sha256(request.content.encode("utf-8")).hexdigest()
                        for row in existing)
        if len(existing) >= 50 and not duplicate:
            raise ValueError("This prototype supports up to 50 uploaded documents.")
        return ingest_document(safe_filename, request.content)
    except (ValueError, RuntimeError, ImportError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.delete("/api/documents/{document_id}")
def remove_document(document_id: int) -> dict[str, Any]:
    if not delete_document(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": document_id}


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    try:
        return answer_question(request.question, top_k=request.top_k)
    except (ValueError, RuntimeError, ImportError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/summary")
def summary(start_date: date | None = None, end_date: date | None = None,
            product: str | None = None) -> dict[str, Any]:
    records = _filtered_records(start_date, end_date, product)
    result = summarize_records(records)
    dates = [str(row.get("created_at", ""))[:10] for row in records if row.get("created_at")]
    result["date_range"] = {"start": min(dates) if dates else None, "end": max(dates) if dates else None}
    result["products"] = sorted({row["product"] for row in list_feedback()
                                 if row.get("product") and str(row["product"]).strip()})
    result["records"] = [_public_record(row) for row in records[:8]]
    trend: dict[str, Counter] = {}
    for row in records:
        day = str(row.get("created_at", ""))[:10]
        label = row.get("sentiment") or "unavailable"
        if day:
            trend.setdefault(day, Counter())[label] += 1
    result["trends"] = [
        {"date": day, **dict(counts)} for day, counts in sorted(trend.items())
    ]
    return result


@app.get("/api/feedback")
def feedback(limit: int = Query(default=500, ge=1, le=1000), search: str | None = None,
             sentiment: str | None = None, language: str | None = None,
             product: str | None = None) -> dict[str, Any]:
    records = list_feedback(limit=1000)
    if search:
        needle = search.casefold()
        records = [row for row in records if needle in (row.get("feedback_text") or "").casefold()
                   or needle in (row.get("product") or "").casefold()]
    if sentiment:
        records = [row for row in records if row.get("sentiment") == sentiment]
    if language:
        records = [row for row in records if row.get("detected_language") == language]
    if product:
        records = [row for row in records if row.get("product") == product]
    return {"total": len(records), "records": [_public_record(row) for row in records[:limit]]}


@app.get("/api/reports/feedback.csv")
def export_feedback_report(start_date: date | None = None, end_date: date | None = None,
                           product: str | None = None, sentiment: str | None = None,
                           language: str | None = None) -> StreamingResponse:
    records = list_feedback(limit=1000)
    if start_date or end_date:
        def within_dates(row: dict[str, Any]) -> bool:
            try:
                row_date = date.fromisoformat(str(row.get("created_at", ""))[:10])
            except ValueError:
                return False
            return not ((start_date and row_date < start_date) or (end_date and row_date > end_date))
        records = [row for row in records if within_dates(row)]
    if product:
        records = [row for row in records if row.get("product") == product]
    if sentiment:
        records = [row for row in records if row.get("sentiment") == sentiment]
    if language:
        records = [row for row in records if row.get("detected_language") == language]
    buffer = io.StringIO(newline="")
    fields = ["id", "feedback_id", "original_text", "normalized_text", "corrected_text", "product",
              "language", "sentiment", "sentiment_confidence", "created_at", "aspects",
              "emotions", "complaint_analysis"]
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in reversed(records):
        public = _public_record(row)
        writer.writerow({**public,
                         "sentiment_confidence": row.get("sentiment_confidence"),
                         "aspects": json.dumps(public.get("aspects", []), ensure_ascii=False),
                         "emotions": json.dumps(row.get("emotions", {}), ensure_ascii=False),
                         "complaint_analysis": json.dumps(public.get("complaint_analysis", {}), ensure_ascii=False)})
    csv_bytes = ("\ufeff" + buffer.getvalue()).encode("utf-8")
    return StreamingResponse(iter([csv_bytes]), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": "attachment; filename=feedback_report.csv"})


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest) -> dict[str, Any]:
    try:
        result = analyze_feedback(
            request.feedback_text,
            language_override=request.language,
            product=request.product,
            source_id=request.feedback_id,
            enable_translation=request.translate,
            enable_correction=request.correct,
            enable_multilingual_sentiment=request.multilingual_sentiment,
        )
        result["record_id"] = save(result)
        return result
    except (ValueError, RuntimeError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/batch")
def batch(request: BatchRequest) -> dict[str, Any]:
    results = []
    for index, row in enumerate(request.rows, start=1):
        text = str(row.get(request.text_column) or "").strip()
        feedback_id = str(row.get(request.id_column) or "").strip() or None if request.id_column else None
        product = str(row.get(request.product_column) or "").strip() or None if request.product_column else None
        if not text:
            results.append({"row": index, "status": "error", "error": "Feedback text is empty."})
            continue
        try:
            result = analyze_feedback(text, product=product, source_id=feedback_id,
                                      enable_translation=request.translate,
                                      enable_correction=request.correct,
                                      enable_multilingual_sentiment=request.multilingual_sentiment)
            result["record_id"] = save(result)
            results.append({"row": index, "status": "analyzed", **_public_record({
                "id": result["record_id"], "source_id": feedback_id,
                "feedback_text": result.get("feedback_text", text),
                "original_text": result.get("original_text"),
                "normalized_text": result.get("normalized_text"),
                "corrected_text": result.get("corrected_text"),
                "raw_text_status": result.get("raw_text_status"),
                "corrections": result.get("corrections", []),
                "correction_status": result.get("correction_status"),
                "emoji_signals": result.get("emoji_signals"),
                "product": product, "detected_language": result["language"]["code"],
                "sentiment": result["sentiment"].get("label"),
                "sentiment_confidence": result["sentiment"].get("confidence"),
                "created_at": date.today().isoformat(), "keywords": result.get("keywords", []),
                "aspects": result.get("aspects", []),
                "complaint_analysis": result.get("complaint_analysis", {}),
                "analysis_metadata": result.get("analysis_metadata", {}),
            }), "translation": result.get("translation", {}).get("text"),
                "sentiment_note": result.get("sentiment", {}).get("note")})
        except (ValueError, RuntimeError, TypeError) as exc:
            results.append({"row": index, "status": "error", "error": str(exc),
                            "feedback_id": feedback_id, "feedback_text": text[:600]})
    return {"processed": sum(row["status"] == "analyzed" for row in results),
            "invalid": sum(row["status"] == "error" for row in results), "results": results}


@app.get("/api/topics")
def topics(n_topics: int = Query(default=8, ge=2, le=12),
           start_date: date | None = None, end_date: date | None = None,
           product: str | None = None) -> dict[str, Any]:
    records = _filtered_records(start_date, end_date, product)
    if len(records) < 3:
        return {"total": len(records), "topics": [], "note": "Analyze at least three messages to discover topics."}
    try:
        found = discover_topics([row["feedback_text"] for row in records], n_topics=n_topics)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    output = []
    for item in found:
        members = [records[i] for i in item["indices"]]
        sentiments = Counter(row.get("sentiment") or "unavailable" for row in members)
        output.append({
            "id": item["topic_id"], "label": item["label"], "keywords": item["keywords"],
            "count": item["count"], "share": item["count"] / len(records),
            "sentiment": sentiments.most_common(1)[0][0],
            "sentiment_counts": dict(sentiments),
            "language_counts": dict(Counter(row.get("detected_language") or "unknown" for row in members)),
            "examples": [row["feedback_text"] for row in members[:3]],
        })
    return {"total": len(records), "topics": sorted(output, key=lambda row: row["count"], reverse=True),
            "note": "TF-IDF/KMeans topic clusters are exploratory; labels are representative terms, not verified categories."}


@app.get("/api/evaluation")
def evaluation() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="No evaluation report has been generated yet.")
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.get("/api/evaluation/reviews")
def review_evaluation() -> dict[str, Any]:
    if not REVIEW_METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="No customer-review evaluation report has been generated yet.")
    return json.loads(REVIEW_METRICS_PATH.read_text(encoding="utf-8"))


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str = ""):
        requested = (FRONTEND_DIST / path).resolve()
        if requested.is_relative_to(FRONTEND_DIST.resolve()) and requested.is_file():
            return FileResponse(requested)
        return FileResponse(FRONTEND_DIST / "index.html")
