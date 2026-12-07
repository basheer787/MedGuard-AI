# Data dictionary

## Feedback record

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `feedback_id` | string | No | Source identifier or generated UUID. Avoid personal identifiers. |
| `feedback_text` | string | Yes | Original user-provided feedback. |
| `product` | string | No | Product or service label. |
| `language` | string | No | Supplied ISO language code; detector output is stored separately. |
| `created_at` | ISO timestamp | No | Source timestamp when available; never infer missing dates. |

## Analysis record

| Field | Type | Meaning |
|---|---|---|
| `detected_language` | string | Predicted language code. |
| `language_confidence` | float | Detector confidence when available. |
| `translated_text` | string/null | English translation; null on disabled, unsupported, or failed translation. |
| `sentiment_original` | string | Original text prediction and confidence. |
| `sentiment_model` | string/null | Classifier name used for the prediction (MiniLM embeddings or TF-IDF baseline). |
| `sentiment_translated` | string/null | Prediction on English translation where supported. |
| `emotions` | JSON | Model-defined labels/scores, not assumed labels. |
| `keywords` | JSON | Extracted terms and scores. |
| `aspects` | JSON | Extracted aspects and sentiment evidence. |
| `topic_id` / `topic_label` | string/null | Cluster assignment and interpretable term-derived label. |
| `model_metadata` | JSON | Exact model IDs/revisions and software versions in the experiment artifacts. |

Store original and derived values separately; preserve provenance and avoid storing unnecessary personal data.
