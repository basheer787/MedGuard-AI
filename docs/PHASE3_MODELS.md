# Phase 3: Aspect Sentiment and Emotion

## Implemented models

- **ABSA:** CPU-sized character TF-IDF + logistic regression polarity classifier. It receives the sentence and an aspect term. Candidate terms are matched from the training split vocabulary, and the most frequent training category is attached to each term. This evaluated prototype is not a general neural span tagger. English and Hindi restaurant models are saved to `artifacts/absa/{en,hi}.joblib`.
- **Emotion:** CPU-sized character TF-IDF + one-vs-rest LinearSVC predicts eight multilabel Plutchik emotions. It supports English, German, Spanish, and French. Scores are uncalibrated decision margins, not confidence probabilities. Other languages are explicitly marked unsupported.

Models are optional at runtime. The FastAPI service does not fetch large checkpoints or require GPUs. Include the trained artifacts in the deployment build to enable these CPU models.

## Training and local evaluation

Run from the repository root after obtaining the source data listed below:

```powershell
.venv\Scripts\python.exe scripts\train_phase3.py
```

Training files live in `datasets/processed/phase3/` (gitignored). The script uses M-ABSA restaurant train/test splits for ABSA and a deterministic random 80/20 sentence split (seed 42) of XED English annotations plus German/Spanish/French projections. It writes models and `reports/phase3_evaluation.json`.

Latest local run:

| Task/language | Evaluation | Score |
|---|---|---:|
| ABSA English | Gold-aspect polarity macro-F1 | 0.5648 |
| ABSA English | End-to-end strict triplet F1 | 0.4304 |
| ABSA Hindi | Gold-aspect polarity macro-F1 | 0.5214 |
| ABSA Hindi | End-to-end strict triplet F1 | 0.3588 |
| Emotion overall | Multilabel micro-F1 / macro-F1 | 0.4424 / 0.4361 |
| Emotion English | Multilabel micro-F1 / macro-F1 | 0.4419 / 0.4359 |
| Emotion German | Multilabel micro-F1 / macro-F1 | 0.3948 / 0.3837 |
| Emotion Spanish | Multilabel micro-F1 / macro-F1 | 0.4820 / 0.4772 |
| Emotion French | Multilabel micro-F1 / macro-F1 | 0.4213 / 0.4131 |

The gold-aspect ABSA score evaluates polarity with gold aspect terms. The strict score includes exact aspect-term matching, category, and sentiment. The training-vocabulary matcher misses unseen expressions. XED's German/Spanish/French labels are projected from aligned subtitles rather than human-annotated customer reviews, so subtitle/customer-service domain shift remains. Results above are this local run and are not interchangeable with scores from different splits or methods.

## Data sources and terms

- M-ABSA restaurant English/Hindi splits: [Hugging Face dataset card](https://huggingface.co/datasets/Multilingual-NLP/M-ABSA), [EMNLP 2025 paper](https://aclanthology.org/2025.emnlp-main.128/). The dataset has aspect-term/category/polarity triplets. The paper describes research-only/non-commercial use; check its terms before external or commercial use.
- XED English annotations and German/Spanish/French projections: [official repository](https://github.com/Helsinki-NLP/XED), [COLING 2020 paper](https://aclanthology.org/2020.coling-main.575/). XED documents eight multilabel emotions, projection-based non-English labels, and CC-BY 4.0 licensing.
- Candidate reviewed but not selected: [XLM-EMO model card](https://huggingface.co/MilaNLProc/xlm-emo-t). It is multilingual social-media research output with four single-label classes and underlying dataset/Twitter terms to check.

## Runtime behavior

- Without an English/Hindi ABSA artifact, the explicitly heuristic aspect baseline remains available.
- Without the emotion artifact, the API reports `not_configured`; unsupported languages report `unsupported_language` rather than a fabricated prediction.
- Emotion output includes model status, labels, the subtitle-domain caveat, and the uncalibrated-margin caveat.
