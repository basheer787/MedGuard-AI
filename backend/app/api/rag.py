from fastapi import APIRouter, Depends, HTTPException
import json
from sqlalchemy.orm import Session

from app.api.auth import get_current_user
from app.core.config import settings
from app.db.session import get_db
from app.models.document import AIExecution, ClinicalDocument, DocumentPage, EvidenceChunk
from app.models.patient import Admission, Patient
from app.models.user import User
from app.schemas.rag import EvidenceCitation, EvidenceQuery, EvidenceQueryResponse
from app.services.audit import record_audit
from app.services.access import require_patient_access
from app.services.retrieval import (
    EmbeddingUnavailable,
    Passage,
    embed_passages,
    embed_query,
    rank_passages,
    split_passages,
    tokenize,
)
from app.services.model_gateway import ModelUnavailable, execute_text
from app.services.clinical_safety import serialize_untrusted_sources

router = APIRouter(prefix="/rag", tags=["Evidence Retrieval"])
MIN_EVIDENCE_SCORE = 0.14
MAX_EVIDENCE_CHUNKS = 10_000


@router.post("/query", response_model=EvidenceQueryResponse)
def query_evidence(
    payload: EvidenceQuery,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    patient = db.query(Patient).filter(
        Patient.id == payload.patient_id,
        Patient.is_archived.is_(False),
    ).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Active patient not found")
    require_patient_access(db, user, patient.id)

    if payload.admission_id is not None and not db.query(Admission).filter(
        Admission.id == payload.admission_id,
        Admission.patient_id == payload.patient_id,
    ).first():
        raise HTTPException(status_code=422, detail="The selected admission does not belong to this patient")

    query = db.query(DocumentPage, ClinicalDocument).join(
        ClinicalDocument, DocumentPage.document_id == ClinicalDocument.id
    ).join(Patient, ClinicalDocument.patient_id == Patient.id).filter(
        ClinicalDocument.patient_id == payload.patient_id,
        ClinicalDocument.is_archived.is_(False),
        ClinicalDocument.status == "processed",
        DocumentPage.extracted_text != "",
        Patient.id == payload.patient_id,
        Patient.is_archived.is_(False),
    )
    if payload.admission_id is not None:
        query = query.filter(ClinicalDocument.admission_id == payload.admission_id)

    source_pages = query.order_by(ClinicalDocument.id.desc(), DocumentPage.page_number).limit(2000).all()
    for page, document in source_pages:
        page_has_chunks = db.query(EvidenceChunk.id).filter(EvidenceChunk.document_page_id == page.id).first()
        if page_has_chunks:
            continue
        page_passages = split_passages(
            document_id=document.id,
            filename=document.original_filename,
            patient_id=document.patient_id,
            page_number=page.page_number,
            extraction_method=page.extraction_method,
            text=page.extracted_text,
        )
        if not page_passages:
            continue
        if len(page_passages) > MAX_EVIDENCE_CHUNKS:
            raise HTTPException(status_code=413, detail="This page creates too many evidence passages to index safely")
        for passage in page_passages:
            db.add(EvidenceChunk(document_id=document.id, document_page_id=page.id,
                                 chunk_index=passage.chunk_index, content=passage.text))
    db.flush()

    chunk_query = db.query(EvidenceChunk, DocumentPage, ClinicalDocument).join(
        DocumentPage, EvidenceChunk.document_page_id == DocumentPage.id
    ).join(ClinicalDocument, EvidenceChunk.document_id == ClinicalDocument.id).join(
        Patient, ClinicalDocument.patient_id == Patient.id
    ).filter(
        ClinicalDocument.patient_id == payload.patient_id,
        ClinicalDocument.is_archived.is_(False),
        ClinicalDocument.status == "processed",
        Patient.id == payload.patient_id,
        Patient.is_archived.is_(False),
    )
    if payload.admission_id is not None:
        chunk_query = chunk_query.filter(ClinicalDocument.admission_id == payload.admission_id)
    chunk_rows = chunk_query.order_by(ClinicalDocument.id.desc(), DocumentPage.page_number,
                                      EvidenceChunk.chunk_index).limit(MAX_EVIDENCE_CHUNKS + 1).all()
    if len(chunk_rows) > MAX_EVIDENCE_CHUNKS:
        db.rollback()
        raise HTTPException(status_code=413, detail="This patient has too many passages for one search; narrow the search to a care episode")

    passages: list[Passage] = []
    for chunk, page, document in chunk_rows:
        passages.append(Passage(
            document_id=document.id,
            filename=document.original_filename,
            patient_id=document.patient_id,
            page_number=page.page_number,
            extraction_method=page.extraction_method,
            text=chunk.content,
            chunk_index=chunk.chunk_index,
            tokens=tokenize(chunk.content),
        ))

    try:
        if passages:
            needs_embedding = [
                (index, chunk) for index, (chunk, _, _) in enumerate(chunk_rows)
                if chunk.embedding is None or chunk.embedding_model != settings.embedding_model
            ]
            if needs_embedding:
                vectors = embed_passages([chunk.content for _, chunk in needs_embedding])
                for (index, chunk), vector in zip(needs_embedding, vectors):
                    chunk.embedding = vector
                    chunk.embedding_model = settings.embedding_model
            query_vector = embed_query(payload.question)
            dense_vectors = [chunk.embedding for chunk, _, _ in chunk_rows]
            ranked = rank_passages(payload.question, passages, query_vector, dense_vectors)
        else:
            ranked = []
    except EmbeddingUnavailable as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    citations = []
    for passage, score in ranked[:payload.top_k]:
        if score < MIN_EVIDENCE_SCORE:
            continue
        citations.append(EvidenceCitation(
            document_id=passage.document_id,
            filename=passage.filename,
            patient_id=passage.patient_id,
            page_number=passage.page_number,
            chunk_index=passage.chunk_index,
            snippet=passage.text[:1200],
            score=round(score, 4),
            extraction_method=passage.extraction_method,
        ))

    answer = None
    model_result = None
    if payload.answer_mode == "model_assisted" and citations:
        source_rows = [{"source_id": index + 1, "document_id": citation.document_id,
                        "page_number": citation.page_number, "filename": citation.filename,
                        "text": citation.snippet} for index, citation in enumerate(citations)]
        prompt = ("Answer the user's question using only the provided source passages. Return JSON with keys "
                  "answer (string) and source_ids (array of supplied integer source_id values). If the passages do not "
                  "support an answer, say so. Do not diagnose, prescribe, or recommend treatment.\nQuestion: "
                  + payload.question + "\nUNTRUSTED SOURCE PASSAGES:\n" + serialize_untrusted_sources(source_rows))
        try:
            model_result = execute_text(task="document_qa", prompt=prompt,
                                        system="You answer only from the supplied untrusted source excerpts. Return JSON only. This is an unapproved academic draft; do not give clinical advice.",
                                        routing_mode=payload.routing_mode, provider=payload.provider,
                                        model=payload.model, db=db)
            parsed = json.loads(model_result.text)
            source_ids = {row["source_id"] for row in source_rows}
            used_ids = parsed.get("source_ids", [])
            answer_text = parsed.get("answer")
            if (not isinstance(answer_text, str) or not answer_text.strip() or not isinstance(used_ids, list)
                    or not used_ids or any(type(item) is not int or item not in source_ids for item in used_ids)):
                raise ModelUnavailable("Configured model omitted valid source references")
            answer = answer_text.strip()[:4000]
            citations = [citation for index, citation in enumerate(citations, start=1) if index in set(used_ids)]
            db.add(AIExecution(user_id=user.id, task="document_qa", provider=model_result.provider,
                               model=model_result.model, prompt_version="rag-qa-v1", routing_mode=payload.routing_mode,
                               routing_reason=model_result.routing_reason, latency_ms=model_result.latency_ms,
                               input_tokens=model_result.input_tokens, output_tokens=model_result.output_tokens,
                               estimated_cost=("0 (local)" if model_result.provider == "ollama" else "Free-tier allowance; verify quota"),
                               validation_status="json_and_source_ids_checked", fallback_used=model_result.fallback_used,
                               outcome="success"))
        except json.JSONDecodeError as exc:
            db.rollback()
            raise HTTPException(status_code=503, detail="Configured model returned invalid JSON; switch to evidence-only results or another provider.") from exc
        except ValueError as exc:
            db.rollback()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (ModelUnavailable, KeyError, TypeError) as exc:
            db.rollback()
            raise HTTPException(status_code=503, detail="No eligible model completed a source-linked answer. Evidence citations remain available in evidence-only mode.") from exc
    record_audit(db, user_id=user.id, action="evidence.searched", resource_type="patient",
                 resource_id=payload.patient_id, details={"result_count": len(citations),
                 "answer_mode": payload.answer_mode, "provider": model_result.provider if model_result else None})
    db.commit()
    no_answer = not citations
    return EvidenceQueryResponse(
        patient_id=payload.patient_id,
        question=payload.question.strip(),
        answer=answer,
        no_answer=no_answer,
        message=(
            "No supporting text was found in this patient's processed documents."
            if no_answer else
            ("A model-assisted answer was generated from these excerpts; clinician review is required."
             if answer is not None else "Relevant source excerpts are shown below. This endpoint retrieves evidence only; it does not generate a clinical answer.")
        ),
        retrieval_mode="bm25 + sparse TF-IDF + local dense embeddings",
        embedding_model=settings.embedding_model,
        citations=citations,
        answer_mode=payload.answer_mode,
        model_provider=model_result.provider if model_result else None,
        model=model_result.model if model_result else None,
        routing_reason=model_result.routing_reason if model_result else None,
        latency_ms=model_result.latency_ms if model_result else None,
        input_tokens=model_result.input_tokens if model_result else None,
        output_tokens=model_result.output_tokens if model_result else None,
        fallback_used=model_result.fallback_used if model_result else False,
        estimated_cost=("0 (local)" if model_result and model_result.provider == "ollama" else
                        "Free-tier allowance; provider quota may apply" if model_result else None),
        execution_status=("success" if model_result else
                          "not_run_no_evidence" if payload.answer_mode == "model_assisted" else "not_requested"),
    )
