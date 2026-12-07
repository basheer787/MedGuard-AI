# MedGuard AI end-to-end synthetic test pack

Every name, date, observation, lab number, medication-like label, and document in this pack is invented. It is **not real patient data, not medical guidance, and not for clinical use**. Do not substitute real patient data into these checks.

## What's included

- Three synthetic patient profiles.
- One discharged admission and one open admission.
- Four selectable PDF source files covering a routine discharge note, conflicting test-only medication rows, a progress note, and a sparse note.
- One optional OCR text-scan PNG. It is a text image for the Documents workflow; it is **not an X-ray**.
- An idempotent loader that creates the patients/admissions and uploads the PDFs through the running API. Existing patient codes, admission references, and filenames are skipped.

`generate_dataset.py` recreates the PDF and PNG fixtures if needed. Run it from the project root with:

```cmd
backend\.venv\Scripts\python.exe test-data\generate_dataset.py
```

## Load it into the local app

Start the backend and frontend, then from the project root run:

```cmd
backend\.venv\Scripts\python.exe test-data\load_dataset.py
```

Enter your MedGuard login email and password when prompted. The password is not echoed or saved. Use a local development account with permission to create records and upload documents. The loader never clears or deletes existing records.

## End-to-end walkthrough

1. **Login and roles:** sign in with your normal account. Test sign-out/sign-in. For role restrictions, an administrator can create a clinician/radiologist account and assign a synthetic patient; records staff should not be able to approve a summary.
2. **Patients:** search `DEMO-E2E-001`, `DEMO-E2E-002`, and `DEMO-E2E-003`; open the profiles. Use a separate disposable synthetic patient to test create, edit, archive, and restore.
3. **Admissions:** check `E2E-ADM-001` (discharged) and `E2E-ADM-002` (open). Use a disposable admission to test update and cancel.
4. **Documents and extraction:** open each uploaded PDF and confirm it is `processed`, has page 1 text, and can be opened/downloaded. Upload `test-data\documents\demo_e2e_003_ocr_scan.png` to case 003 to exercise OCR. If Tesseract is missing, the app may correctly mark it `needs_ocr` and show an installation warning.
5. **Evidence retrieval:** select case 001 and ask “What symptoms are recorded?”; citations should point to its discharge note. Ask “What does the medication worksheet say?”; verify the returned evidence preserves the explicit test-only disclaimer. Select case 003 and ask what is missing.
6. **Summary review:** create an evidence-only draft for cases 001 and 003. If a model is configured and eligible, also generate a model-assisted draft. Inspect page citations, missing information, medication handling, and claim checks. Keep it in draft until an authorized clinician reviews it. A lexical `supported` label is only a source-text match, not clinical validation.
7. **Model routing:** compare automatic and manual for clinical extraction or discharge summary. Select an eligible manual provider/model and compare; the preview should call no model. Then use only the synthetic source text to separately run a model request. Compare does not decide clinical quality.
8. **Evaluations and audit:** run the built-in evaluation suite and inspect PASS/FAIL/BLOCKED. Inspect audit events using an administrator account after data creation and workflow actions.
9. **X-ray research:** open X-ray research and check checkpoint status. This pack intentionally does not invent an X-ray or model checkpoint. Without a trained checkpoint, `predict` should report that inference is unavailable. A real NIH ChestX-ray14 dataset/checkpoint requires separate access, storage, training, and validation; model scores/Grad-CAM are research outputs, not diagnoses.

## Fixture map

| Record | Admission | PDF(s) | What to exercise |
|---|---|---|---|
| Casey Fictional · `DEMO-E2E-001` | `E2E-ADM-001` · discharged | discharge + medication worksheet | Evidence citations, dates, missing fields, explicit conflicting fictional medication rows, source-grounded summary |
| Taylor Example · `DEMO-E2E-002` | `E2E-ADM-002` · open | progress note | Open-admission linkage, symptoms, structured sample observations, undocumented diagnosis/medication fields |
| Jules Sample · `DEMO-E2E-003` | none | sparse note; optional OCR scan | Patient-only documents, retrieval, missing-information handling, OCR status |

The pack exercises the application’s record/document workflows. It does not make a model's output correct, provision provider keys, create a clinician reviewer, train the X-ray model, or certify clinical performance.
