# Phase 6: Explainability and Inference Monitoring

## Prediction explanations

- Classical sentiment, ABSA polarity, and emotion models expose signed character/TF-IDF feature contributions from their actual linear coefficients. Sentiment explains the selected-vs-runner-up logit margin; emotion shows the positive features contributing to each emitted class margin.
- The user-facing explanation shows the top supporting/opposing features with a note that these are model contributions, not causes. Because the current vectorizers use character n-grams, some evidence snippets are fragments rather than readable words.
- MiniLM embedding sentiment deliberately returns an unavailable token-level explanation. Embedding dimensions do not identify words, and no calibrated occlusion/gradient method has been validated for this model.
- Rule modules keep their direct evidence: complaint matched phrases, emoji interpretations, correction changes, and RAG source chunks. They are identified as heuristics/rules rather than model attribution.

## Trace and monitoring

New analyses return and store `analysis_metadata` with trace version, UTC capture time, total latency, CPU runtime, selected model IDs, component statuses, and degraded/fallback components. Migration v5 adds the JSON-encoded field with an empty-object legacy default.

`GET /api/monitoring` aggregates only the latest 1,000 stored records. It returns trace coverage, fallback count, mean/p50/p95 latency, status counts, and model ID counts. It does not return feedback text. The React Configuration view and Streamlit Project page display the aggregates.

## Limits

- Feature contributions are local to the linear model and representation; they do not prove a word caused the sentiment.
- Embedding sentiment, language detection, clustering, and RAG retrieval do not yet have feature/token attribution beyond their available output metadata/evidence.
- Latency measures the full analysis call but is not a distributed trace. It does not include frontend timing, network overhead, cold-start breakdowns, or GPU metrics.
- Monitoring is based on saved records. No alerting, dashboards, retention policy, auth, or production telemetry exporter is configured.
