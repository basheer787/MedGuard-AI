# Multilingual Customer Feedback Translator & Analyzer

**Short project report · NLP-40 · November 2026**

## Problem statement

Customer teams receive short messages in different languages and need a quick way to inspect sentiment, common themes, and individual feedback. This project provides a local academic prototype that analyzes one message or a CSV, shows a language estimate and sentiment prediction, optionally translates supported non-English messages to English, and stores analyses in a searchable dashboard.

The prototype is an academic research system, not a production classifier. Sentiment has been evaluated separately on multilingual tweets and a sampled six-language customer-review corpus. These results do not establish performance for unsupported languages, code-mixed messages, or other review sources.

## Dataset and preprocessing

The benchmark is Cardiff NLP’s [`tweet_sentiment_multilingual`](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual) dataset. This experiment uses its English, Hindi, and Spanish configurations with three labels: negative, neutral, and positive. The source train, validation, and test splits are preserved: 5,517 / 972 / 2,610 rows, respectively. The selected dataset was audited for missing values, blank texts, label distribution, and duplicate text before training; the three sentiment classes have 3,033 examples each overall. Dataset attribution and the source’s CC-BY-3.0 and Twitter terms are documented in `docs/model_documentation.md`.

Preprocessing uses Unicode normalization, whitespace cleanup, and URL replacement. It preserves punctuation and negation because they can carry sentiment. Duplicate texts are checked before fitting. The application detects Hindi and several South Indian scripts from their Unicode ranges; that script hint is evidence about the writing system, not a validated sentiment score. Batch CSV input is size- and row-bounded, and blank or invalid rows are shown for review.

For customer-review validation, a reproducible 35,974-row sample from the Multilingual Amazon Reviews Corpus (MARC) preserves the source train/validation/test partitions (14,995 / 5,994 / 14,985 after exact duplicate removal). It covers English, German, Spanish, French, Japanese, and Chinese. The review body is used without the title. Ratings map to sentiment as 1–2 negative, 3 neutral, and 4–5 positive. This label mapping is a proxy; review text may express mixed sentiment that differs from its overall rating. Follow the corpus's research/non-commercial terms. MARC has no Hindi or Telugu subset.

## NLP pipeline and application

The pipeline is modular Python: text validation → language hint → sentiment prediction → optional translation → keyword/aspect extraction → local persistence. The app uses the trained MiniLM sentence-embedding classifier when the optional transformer runtime and bundle are available, and falls back to TF-IDF word/bigram + class-balanced Logistic Regression otherwise. The MiniLM model uses frozen multilingual embeddings with a Logistic Regression head trained on the benchmark's training partition. Aspect signals use a small lexical baseline; topic discovery uses TF-IDF with KMeans. Both require human interpretation. Emotion is not presented as a validated model output.

The project includes a React + TypeScript + Vite dashboard backed by FastAPI, and a Streamlit companion demo for the course application requirement. The API supports dashboard summaries, single-message analysis, batch analysis, feedback search, topics, and evaluation. Local storage uses automatically created SQLite. Local use does not require API keys or a hosted database. Optional translation uses the local Helsinki-NLP OPUS-MT multilingual-to-English checkpoint; its model card lists Apache-2.0. Translation still needs reference-based evaluation.

## Evaluation and error analysis

Both sentiment models use the same official held-out partitions. No test examples are used for fitting. The MiniLM checkpoint is a general multilingual embedding model rather than a sentiment-finetuned checkpoint; its upstream card lists Apache-2.0. Full settings, per-language results, confusion matrices, and error records are in `reports/model_comparison.json`.

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 46.40% | 46.16% | 48.20% | 48.03% | 48.20% | 48.07% |
| MiniLM multilingual embeddings + Logistic Regression | 51.85% | 51.81% | 58.62% | 58.44% | 58.62% | 58.33% |

The same model comparison was run independently on the review-domain splits:

| Review model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Character TF-IDF + Logistic Regression | 65.17% | 60.82% | 65.30% | 60.81% | 60.76% | 60.76% |
| Frozen MiniLM embeddings + Logistic Regression | 66.43% | 63.39% | 65.84% | 63.28% | 62.76% | 62.57% |

On this sample MiniLM adds 1.81 percentage points of test macro F1. MiniLM per-language test macro F1 is German 64.70%, English 62.18%, Spanish 64.08%, French 64.99%, Japanese 60.12%, and Chinese 58.94%. Neutral F1 is 39.98%, the weakest class. These values are specific to star-derived review labels and should not be generalized to other languages or review sources. Full confusion matrices, per-language metrics, and five errors per model are in `reports/review_model_comparison.json` and `docs/evaluation.md`.

The modern embedding model improves test macro F1 by 10.27 percentage points on this benchmark. Per-language test macro F1 is English 65.72% (n=870), Hindi 47.90% (n=870), and Spanish 61.46% (n=870). The uneven results show the model’s performance differs by language. Malayalam is detected in the app but has no labeled benchmark split, so no Malayalam sentiment accuracy or F1 is claimed.

Examples of MiniLM held-out errors and likely explanations:

1. **Neutral → negative:** “#latestnews … #politics … #Israel + #Palestine - Protesting Rise Of Alt-Right At…” Political topics may evoke negative associations even in an informational headline.
2. **Neutral → negative:** “Sentinel Editorial: FBI’s Comey ‘had no one of middle class families.” A fragmented headline lacks context, leaving isolated terms to dominate.
3. **Positive → negative:** “I'm not even catholic, but pope francis is my dude… tell me everything is okay.” Informal praise combines with negation and contrast; the model misses pragmatic polarity.
4. **Positive → negative:** “Samsung to Bring Android 7.0 Nougat to Galaxy S6… - Softpedia News.” The positive label may depend on news context not stated directly in the headline.

Review-domain error examples illustrate distinct issues:

1. **Negative → positive:** “These headphones were great in the beginning… Unfortunately, they crapped out about a year after I purchased them.” The model underweights the failure after positive setup.
2. **Negative → neutral:** “The clear backing lacks the stickiness to keep the letters adhered… It’s so frustrating…” A specific defect has limited general sentiment vocabulary.
3. **Neutral → negative:** “Product arrived bent on all corners. The bubble mailer alone will not ship it in perfect condition.” The review body sounds more negative than its three-star label.
4. **Neutral → positive:** “This system is not as simple… The voice quality of the Caller ID announcement is poor…” Mixed product signals are difficult to combine.
5. **Positive → neutral:** “They do seem to keep the bugs off the outside light but they are not very bright.” The four-star rating is more positive than the qualified body text.

These are descriptive test failures and do not establish a single causal mechanism. The dataset’s social-media domain also differs from customer feedback. No BLEU/chrF translation score is reported because the project has no human reference translations.

## Future scope

The next research step is to obtain suitably licensed, labeled Hindi and Telugu customer reviews for held-out evaluation. The current MARC run measures six other languages. Additional work could evaluate translation against human references, label aspect sentiment for a small human-reviewed sample, examine code-mixed text, compare class-specific errors, and complete hosted persistence/deployment. No student or team name/roll number is entered because instructor confirmation is required first.

## References

- Barbieri et al. (2022), [XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond](https://aclanthology.org/2022.lrec-1.27/).
- Hugging Face, [paraphrase-multilingual-MiniLM-L12-v2 model card and pinned revision](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42).
- Evaluation details, error analysis, model/data notes, and exact run commands: `docs/evaluation.md`, `docs/model_documentation.md`, and `README.md`.
