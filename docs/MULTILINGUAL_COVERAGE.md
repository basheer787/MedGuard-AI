# Multilingual coverage

Language identification and sentiment classification are separate capabilities. The detector may identify a language even when this project has no direct sentiment model for it.

## Language identification

The default detector uses script hints and `langdetect`. For broader coverage, install the optional `fasttext-wheel` dependency from `requirements-models.txt`, then download the compressed fastText `lid.176.ftz` model:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv\Scripts\python.exe scripts\download_language_model.py
```

The model recognizes 176 language labels. It is not bundled with the repository. The local workspace model was installed and smoke-checked for English, Hindi, and Spanish. The compressed model is CC-BY-SA 3.0; review attribution/share-alike requirements before redistributing it. On hosted services, set `LANGUAGE_MODEL_PATH` to a provisioned model file only if the service can store/load it.

## Sentiment

The default review sentiment path remains the project's existing evaluated model/domain routing. The optional multilingual candidate is `lxyuan/distilbert-base-multilingual-cased-sentiments-student`, whose model card lists Arabic, German, English, Spanish, French, Hindi, Indonesian, Italian, Japanese, Malay, Portuguese, and Chinese. Enable **Try the optional multilingual sentiment model** in single or batch analysis to request it. First use downloads roughly 540 MB and runs on CPU; results are explicitly labeled as unevaluated on this project's feedback data.

For other supported translation source languages, **Translate non-English feedback** can request local OPUS-MT translation before analysis. This is an indirect estimate; translation quality and translated sentiment are not guaranteed or evaluated for every language. Emotion, aspects, and complaint signals may use the requested English translation and include that input provenance in the result.

The API's `/api/capabilities` endpoint reports whether fastText is actually available and which optional sentiment/translation routes are configured. Never interpret identification coverage as sentiment coverage.

## Resource guidance

Keep transformer inference opt-in on local machines. The multilingual sentiment model and translation model can exceed memory and cold-start budgets on small Render instances. Do not load both models into a small hosted API process; use a separate inference service or a suitable machine if hosted inference is required.
