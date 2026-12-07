from __future__ import annotations

import re
import json
from collections import defaultdict

from app.models.document import ClinicalDocument, DocumentPage
from app.schemas.summary import DischargeSummaryContent, EvidenceStatement, SummaryCitation

SECTION_KEYWORDS = {
    "diagnoses": ("diagnosis", "diagnosed", "impression", "assessment"),
    "presenting_complaints": ("presenting", "chief complaint", "symptom", "chest pain", "shortness of breath", "cough"),
    "relevant_history": ("history", "medical history", "allergy"),
    "medications": ("medication", "prescription", "drug", "tablet", "dose", "dosage", "mg", "mcg"),
    "procedures_and_treatments": ("procedure", "treatment", "administered", "therapy"),
    "investigations": ("laboratory", "lab result", "investigation", "test result", "imaging", "oxygen saturation"),
    "discharge_instructions": ("discharge instruction", "instruction", "return if", "warning sign"),
    "follow_up": ("follow-up", "follow up", "review in", "appointment"),
    "discharge_date": ("discharge date", "discharged on"),
    "hospital_course": ("hospital course", "during the stay", "during hospitalization",
                        "was admitted", "underwent", "received treatment", "course of care"),
}

REQUIRED_SECTIONS = {
    "diagnoses": "Documented diagnoses",
    "presenting_complaints": "Presenting complaints",
    "relevant_history": "Relevant clinical history",
    "hospital_course": "Hospital course",
    "investigations": "Investigations",
    "procedures_and_treatments": "Procedures and treatments",
    "medications": "Medication reconciliation",
    "discharge_instructions": "Discharge instructions",
    "follow_up": "Follow-up information",
}

REVIEWER_ROLES = {"clinician", "administrator"}

_DEMO_BOILERPLATE = (
    "synthetic demo note", "fictional patient:", "sample identifier:",
    "fabricated training text", "fictional label", "used only to verify",
    "not clinical guidance", "not a real patient record", "fabricated for software testing only",
    "not medical advice", "not a real care plan", "medguard ai", "synthetic training content",
    "not for clinical care", "synthetic discharge note", "source material for testing",
    "fictional discharge note",
    "no dose, diagnosis, or treatment instruction is provided",
    "this entire document is fabricated for software testing",
    "it describes no real person", "do not use it for care",
    "fictional software fixture", "synthetic test data", "not for clinical use",
)
_DOCUMENT_HEADINGS = {
    "presenting complaint", "presenting complaints", "relevant history", "investigations",
    "medication text", "follow-up", "follow up", "sample discharge note",
}


def serialize_untrusted_sources(items: list[dict]) -> str:
    """Represent record content as inert JSON data for prompts and fixtures."""
    return json.dumps({"untrusted_source_data": items}, ensure_ascii=False)


def _sentences(text: str) -> list[str]:
    # Preserve source text; this is not a generative paraphrase.
    return [piece.strip(" -\t") for piece in re.split(r"(?<=[.!?])\s+|\n+", text)
            if len(piece.strip()) >= 18][:80]


def _is_demo_boilerplate(sentence: str) -> bool:
    lower = sentence.casefold().strip()
    normalized = re.sub(r"[^a-z0-9 ]+", "", lower).strip()
    return (normalized in _DOCUMENT_HEADINGS
            or bool(re.match(r"^(?:patient|record id|sample identifier|admission reference|admission date|department|status)\s*:", lower))
            or bool(re.match(r"^(?:medguard ai\s*[-|:]|(?:synthetic|fictional)\s+(?:intake|discharge|progress) note\b)", lower))
            or bool(re.fullmatch(r"demo[ -]?[a-z0-9-]{5,}", normalized))
            or bool(re.fullmatch(r"[a-z][a-z .'-]{1,40} \(synthetic\)", lower))
            or any(marker in lower for marker in _DEMO_BOILERPLATE)
            or bool(re.match(r"^the note mentions .+ once[.!]?$", lower)))


def _classify_sentence(sentence: str) -> str | None:
    lower = sentence.casefold()
    scores: dict[str, int] = {}
    for section, keys in SECTION_KEYWORDS.items():
        matched = 0
        for key in keys:
            pattern = r"(?<!\w)" + r"\s+".join(map(re.escape, key.split())) + r"(?!\w)"
            if re.search(pattern, lower):
                matched += 1
        if matched:
            scores[section] = matched
    return max(scores, key=scores.get) if scores else None


def _explicit_missing_section(sentence: str) -> str | None:
    lower = sentence.casefold()
    missing_markers = ("not included", "not provided", "not recorded", "not documented",
                       "not listed", "not mentioned", "unavailable", "unknown",
                       "no diagnosis", "no medication", "no treatment", "no follow-up",
                       "no follow up", "no discharge instruction", "no hospital course")
    if not any(marker in lower for marker in missing_markers):
        return None
    return _classify_sentence(sentence)


def build_extract_summary(patient, admission, pages: list[tuple[ClinicalDocument, DocumentPage]]) -> DischargeSummaryContent:
    grouped: dict[str, list[EvidenceStatement]] = defaultdict(list)
    explicitly_missing: set[str] = set()
    for document, page in pages:
        for chunk_index, sentence in enumerate(_sentences(page.extracted_text)):
            if _is_demo_boilerplate(sentence):
                continue
            missing_section = _explicit_missing_section(sentence)
            if missing_section in REQUIRED_SECTIONS:
                explicitly_missing.add(REQUIRED_SECTIONS[missing_section])
                continue
            target = _classify_sentence(sentence)
            if target is None:
                continue
            ref = SummaryCitation(document_id=document.id, filename=document.original_filename,
                                  page_number=page.page_number, chunk_index=chunk_index)
            grouped[target].append(EvidenceStatement(text=sentence[:3000], citations=[ref]))
    patient_line = f"{patient.patient_code}. {patient.display_name}."
    if patient.date_of_birth:
        patient_line += f" {patient.date_of_birth.isoformat()}"
    patient_ref = SummaryCitation(source_type="patient_record", filename="Patient record",
                                  page_number=None, document_id=None, chunk_index=0)
    grouped["patient_information"].insert(0, EvidenceStatement(text=patient_line, citations=[patient_ref]))
    if admission:
        admission_ref = SummaryCitation(source_type="admission_record", filename="Admission record",
                                        page_number=None, document_id=None, chunk_index=0)
        grouped["admission_details"].append(EvidenceStatement(
            text=f"Admission reference {admission.admission_reference}; status {admission.status}.",
            citations=[admission_ref]))
        if admission.discharge_date:
            grouped["discharge_date"].append(EvidenceStatement(
                text=admission.discharge_date.isoformat(),
                citations=[admission_ref]))
    missing = [label for field, label in REQUIRED_SECTIONS.items() if not grouped[field]]
    missing.extend(label for label in explicitly_missing if label not in missing)
    # Compare statements that mention the same medication name and contain different numeric dose tokens.
    medication_statements = grouped["medications"]
    conflicts: list[str] = []
    for index, left in enumerate(medication_statements):
        left_nums = set(re.findall(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)\b", left.text, re.I))
        for right in medication_statements[index + 1:]:
            if left.text.split()[0:1] and left.text.split()[0].casefold() in right.text.casefold():
                right_nums = set(re.findall(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)\b", right.text, re.I))
                if left_nums and right_nums and left_nums != right_nums:
                    conflicts.append(f"Medication text contains differing dose values: '{left.text[:180]}' vs '{right.text[:180]}'. Review both sources.")
    return DischargeSummaryContent(
        patient_information=grouped["patient_information"], admission_details=grouped["admission_details"],
        discharge_date=grouped["discharge_date"], diagnoses=grouped["diagnoses"],
        presenting_complaints=grouped["presenting_complaints"], relevant_history=grouped["relevant_history"],
        hospital_course=grouped["hospital_course"], investigations=grouped["investigations"],
        procedures_and_treatments=grouped["procedures_and_treatments"], medications=medication_statements,
        discharge_instructions=grouped["discharge_instructions"], follow_up=grouped["follow_up"],
        missing_information=missing, contradictions=conflicts, review_status="draft")


def verify_summary(content: DischargeSummaryContent, source_texts: list[str], *,
                   source_map: dict[tuple[int, int], str] | None = None,
                   patient_text: str = "", admission_text: str = "") -> list[dict]:
    claims: list[dict] = []
    for field in DischargeSummaryContent.model_fields:
        value = getattr(content, field)
        if not isinstance(value, list):
            continue
        for statement in value:
            if not isinstance(statement, EvidenceStatement):
                continue
            text = statement.text
            # These are direct quotations/extracts; do not imply clinical correctness.
            evidence = []
            for citation in statement.citations:
                if citation.source_type == "patient_record":
                    evidence.append(patient_text)
                elif citation.source_type == "admission_record":
                    evidence.append(admission_text)
                elif citation.document_id and citation.page_number and source_map:
                    source = source_map.get((citation.document_id, citation.page_number))
                    if source is not None:
                        evidence.append(source)
            claim_tokens = set(re.findall(r"[a-z0-9]+", text.casefold()))
            evidence_tokens = set(re.findall(r"[a-z0-9]+", " ".join(evidence).casefold()))
            overlap = len(claim_tokens & evidence_tokens) / max(1, len(claim_tokens))
            claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
            evidence_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(evidence)))
            found = bool(evidence) and overlap >= 0.55 and claim_numbers.issubset(evidence_numbers)
            claims.append({"claim": text[:500], "category": field,
                           "status": "supported" if found else "not_found",
                           "source_references": [citation.model_dump() for citation in statement.citations],
                           "evidence_overlap": round(overlap, 3),
                           "note": "Lexical source check only; this is not a clinical validation."})
    return claims
