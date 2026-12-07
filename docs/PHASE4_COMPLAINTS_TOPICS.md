# Phase 4: Complaint, Urgency, and Topic Signals

## Complaint and urgency

The analysis API now returns and stores `complaint_analysis`: matched complaint categories, matched phrases, a separate urgency level, and urgency evidence. English, Hindi, Spanish, and French phrase lists cover payment, delivery, refund, product defect, and customer-service issues. Urgency is a separate transparent rule: explicit safety/fraud/urgent phrases raise high; time pressure or a matched complaint raises medium; otherwise low. The output status is `rules_baseline`.

There are no complaint-type or urgency labels in the currently available review datasets. These rules have no measured precision/recall and should be treated as triage cues, not authoritative predictions. Negation is handled for a small set of simple forms; paraphrases, mixed languages, and other languages can be missed. A reviewed, labeled customer-support sample is needed before claiming model quality.

## Topic discovery

The dashboard's existing TF-IDF + K-Means output remains an exploratory baseline, not a validated categorizer. An optional offline script, `scripts/compare_topics.py`, compares K-Means and BERTopic on the same seeded sample of English MARC customer reviews using topic count, outlier rate, representative-term diversity, and runtime. Since no human topic labels exist, these are intrinsic descriptive measures only.

BERTopic is deliberately excluded from the hosted API dependencies. Optional pins are listed in `requirements-topics.txt`. The same-sample comparison was run locally on 1,500 English MARC customer reviews (seed 42). Results are in `reports/topic_method_comparison.json`: TF-IDF K-Means produced 8 clusters with 0.7375 top-term diversity in 0.71 seconds; BERTopic produced 2 clusters, 0.0 outliers, and 0.9 top-term diversity in 68.31 seconds. BERTopic used the cached `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` embedding model, an English stop-word bigram vectorizer, and seeded UMAP (random state 42). These intrinsic values are descriptive only; without human topic labels they do not establish better business-topic accuracy. Runtime is machine-dependent.

The comparison script accepts `TOPIC_EMBEDDING_MODEL` to select a local or Hub checkpoint. BERTopic and sentence-transformers remain excluded from the hosted API dependencies and should not be loaded in a small Render service.
