# Evaluation plan

## Initial measured baseline — 2026-11-24

Dataset: `cardiffnlp/tweet_sentiment_multilingual`, English, Hindi, Spanish configs, downloaded with `datasets==3.6.0`. The official train/validation/test splits were preserved. The selected data totals 9,099 rows (5,517 train, 972 validation, 2,610 test). The audit found no missing or blank text, no missing labels, and no duplicate texts in this selection. Each sentiment label has 3,033 records overall. Source is CC-BY-3.0 with Twitter Terms/API Terms obligations; see the model/data document. This is a Twitter sentiment benchmark, not customer review data.

Model: word and bigram TF-IDF + balanced Logistic Regression; trained on the official train split. No hyperparameter selection used the test split. Random state 42 is set for the estimator; source splits are official and unchanged.

| Split | Accuracy | Macro precision | Macro recall | Macro F1 | N |
|---|---:|---:|---:|---:|---:|
| Validation | 0.4640 | 0.4605 | 0.4640 | 0.4616 | 972 |
| Test | 0.4820 | 0.4803 | 0.4820 | 0.4807 | 2,610 |

Test macro-F1 by language:

| Language | Accuracy | Macro F1 | N |
|---|---:|---:|---:|
| English | 0.4851 | 0.4849 | 870 |
| Hindi | 0.4621 | 0.4591 | 870 |
| Spanish | 0.4989 | 0.4975 | 870 |

Test confusion matrix, row = gold and column = predicted, ordered negative / neutral / positive:

```text
[[466, 237, 167],
 [272, 345, 253],
 [203, 220, 447]]
```

### Held-out error examples and analysis

These are actual test-set rows/predictions from the baseline. Excerpts are included for academic error analysis; the dataset itself is not redistributed in the repository.

| Gold → prediction | Test text excerpt | Likely issue |
|---|---|---|
| Negative → positive | “Trying to have a conversation with my dad about vegetarianism is the most pointless infuriating thing ever…” | Strong negative phrase was outweighed by sparse lexical associations; the model does not reason over the sentence. |
| Negative → positive | “Looks like Flynn isn't too pleased with me, he blocked me.” | The negated phrase “isn't too pleased” and social context are difficult for bag-of-words features. |
| Positive → negative | “i'm not even catholic, but pope francis is my dude… tell me everything is okay.” | Negation and contrast across clauses interact with sentiment words; lexical features do not reliably model scope. |
| Positive → neutral | “You are a stand up guy and a Gentleman Vice President Pence” | Positive wording is short and context-dependent, making the class evidence sparse. |

These results are not evidence of customer-review performance.

## Classical vs. modern embedding comparison

To address the model comparison requirement, TF-IDF + Logistic Regression was compared with Logistic Regression trained on frozen multilingual MiniLM embeddings. Both classifiers used the official 5,517 train / 972 validation / 2,610 test partition, the same three labels and languages, class balancing, and seed 42. The transformer weights were not fine-tuned; mean-pooled MiniLM embeddings were fitted only on the training examples. No test-set tuning was done. The checkpoint and revision are recorded in `reports/model_comparison.json` and `docs/model_documentation.md`.

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF word/bigram + Logistic Regression | 46.40% | 46.16% | 48.20% | 48.03% | 48.20% | 48.07% |
| Frozen multilingual MiniLM embeddings + Logistic Regression | 51.85% | 51.81% | 58.62% | 58.44% | 58.62% | 58.33% |

The modern embedding experiment improves test macro F1 by 10.27 percentage points on this tweet benchmark. This is a measured comparison, not a claim that customer-review accuracy improves. Per-language test results are:

| Language (n=870 each) | TF-IDF accuracy / macro F1 | MiniLM accuracy / macro F1 |
|---|---:|---:|
| English | 48.51% / 48.49% | 66.09% / 65.72% |
| Hindi | 46.21% / 45.91% | 48.16% / 47.90% |
| Spanish | 49.89% / 49.75% | 61.61% / 61.46% |

The MiniLM test confusion matrix (actual rows and predicted columns in negative / neutral / positive order) is `[[596, 176, 98], [270, 401, 199], [147, 190, 533]]`. The benchmark is balanced by class and language, but results differ by language; gains are smaller for Hindi than for English and Spanish.

### Modern-model held-out errors

These are actual held-out MiniLM classifier errors from the report artifact:

| Gold → predicted | Example | Likely failure mode |
|---|---|---|
| Neutral → negative | “#latestnews … #politics … #Israel + #Palestine - Protesting Rise Of Alt-Right At…” | Topic and political terms can trigger negative associations even when a headline is informational. |
| Neutral → negative | “Sentinel Editorial: FBI’s Comey ‘had no one of middle class families.” | Fragmented headline text is missing context; the representation may over-weight isolated terms. |
| Positive → negative | “I'm not even catholic, but pope francis is my dude… tell me everything is okay.” | Informal praise, negation, and contrast need compositional and pragmatic interpretation. |
| Positive → negative | “Samsung to Bring Android 7.0 Nougat to Galaxy S6… - Softpedia News” | The label likely relies on news context not explicit in the short headline; named entities and announcement wording can mislead. |

These cases show that contextual polarity and incomplete social-media snippets remain difficult even with pretrained multilingual embeddings. The examples are descriptive, not proof of a single causal mechanism.

## Customer-review-domain experiment · six MARC languages

To test the customer-feedback domain directly, a reproducible sample of the Multilingual Amazon Reviews Corpus (MARC) was drawn from its official train/validation/test splits. The selected run contains 35,974 unique review bodies after dropping 26 exact duplicates: 14,995 train, 5,994 validation, and 14,985 test rows. It covers English, German, Spanish, French, Japanese, and Chinese. Star ratings map to three labels (1–2 negative, 3 neutral, 4–5 positive). This star-to-sentiment mapping is a proxy label: a review's body can express mixed or different sentiment from its overall rating. Follow the corpus's research/non-commercial terms; raw review text is not committed. Sampling details are in `datasets/processed/customer_reviews_multilingual.manifest.json`; complete metrics and error records are in `reports/review_model_comparison.json`.

Both models use the exact same preserved splits. Character n-gram TF-IDF + balanced Logistic Regression is the classical baseline. The modern model uses frozen multilingual MiniLM embeddings (attention-mask mean pooling, L2 normalization) plus a Logistic Regression head. The transformer is not fine-tuned. The model revision, package versions, confusion matrices, per-language reports, and five error cases per model are in the JSON report.

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro precision | Test macro recall | Test macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Character TF-IDF + Logistic Regression | 65.17% | 60.82% | 65.30% | 60.81% | 60.76% | 60.76% |
| Frozen MiniLM embeddings + Logistic Regression | 66.43% | 63.39% | 65.84% | 63.28% | 62.76% | 62.57% |

MiniLM improves held-out accuracy by 0.54 percentage points and macro F1 by 1.81 points on this sample. The per-language test results are:

| Language | TF-IDF accuracy / macro F1 | MiniLM accuracy / macro F1 | Test support |
|---|---:|---:|---:|
| German | 67.01% / 62.89% | 67.73% / 64.70% | 2,498 |
| English | 64.68% / 60.05% | 66.40% / 62.18% | 2,500 |
| Spanish | 66.41% / 62.11% | 67.78% / 64.08% | 2,495 |
| French | 66.76% / 62.74% | 69.16% / 64.99% | 2,497 |
| Japanese | 65.88% / 60.34% | 62.36% / 60.12% | 2,500 |
| Chinese | 61.04% / 56.31% | 61.60% / 58.94% | 2,495 |

Neutral remains the hardest class: MiniLM neutral F1 is 39.98%; the confusion matrix shows 1,419 of 2,999 neutral reviews correctly classified. Results are specific to this balanced MARC sample and star-derived labels. They do not validate Hindi, Telugu, Malayalam, code-mixed text, or other customer-review sources.

### Five MiniLM held-out errors

These are actual test-split errors selected to show distinct gold-to-predicted classes. Some may partly reflect ambiguity between review-body sentiment and the overall star-derived label.

| Language | Gold (stars) → prediction | Test text excerpt | Possible issue to inspect |
|---|---|---|---|
| English | Negative (1) → positive | “These headphones were great in the beginning… Unfortunately, they crapped out about a year after I purchased them.” | Positive setup is followed by a decisive failure; the model underweights the contrast. |
| English | Negative (1) → neutral | “The clear backing lacks the stickiness to keep the letters adhered… It’s so frustrating…” | A specific product defect is described with limited general sentiment vocabulary. |
| English | Neutral (3) → negative | “Product arrived bent on all corners. The bubble mailer alone will not ship it in perfect condition.” | A neutral star label can coexist with a negative-sounding review body. |
| English | Neutral (3) → positive | “This system is not as simple… The voice quality of the Caller ID announcement is poor…” | The model may overvalue positive product language in a mixed review. |
| English | Positive (4) → neutral | “They do seem to keep the bugs off the outside light but they are not very bright.” | A four-star rating is more positive than the qualified wording in the review body. |

The report's five examples are actual held-out errors and happen to be English; per-language scores above show results for all six languages. These examples are descriptive and should be reviewed with the original ratings and context before assigning a cause.

The embedding model card lists Apache-2.0; its exact revision, experiment settings, split sizes, per-language reports, confusion matrices, and example errors are in `reports/model_comparison.json`. The source data is not checked in; retrieve it with the provided downloader and follow its attribution and Twitter terms.

## Required experiment

- Keep duplicate detection before splitting and use fixed stratified or official train/validation/test partitions without leakage.
- Compare a classical TF-IDF baseline with pretrained multilingual embeddings on the same fixed split. **Completed for the tweet benchmark.**
- Report accuracy, macro precision, macro recall, macro F1, per-class support, and confusion matrix on the held-out test set. **Completed for both classifiers.**
- Report per-language metrics only when each language has adequate labeled test examples. Explicitly flag unsupported/low-resource languages.
- Evaluate translation with BLEU/chrF only where human reference translations exist.
- Evaluate emotion and aspect extraction against labeled examples with per-label precision/recall/F1; otherwise mark them exploratory.
- For translation-versus-original comparison, report prediction agreement and inspect mismatches. Do not attribute differences to translation alone because model-language/domain effects are confounded.
- Acquire and evaluate additional appropriately licensed customer-review data for Hindi, Telugu, and other target languages. The current MARC sample covers six languages, while the separate tweet benchmark covers English, Hindi, and Spanish.

## Error analysis template

Populate 3–5 examples from actual held-out predictions:

| ID | Language | Gold | Prediction | Error type | Why it may have failed | Follow-up |
|---|---|---|---|---|---|---|
| See above | English, Hindi, Spanish | Varies | Varies | Negation, context, incomplete snippets | See baseline and modern-model examples above | Evaluate against labeled customer reviews |

## Generated artifacts

Store confusion matrices, metrics JSON/CSV, and error cases under `reports/` or `artifacts/`; do not commit large datasets or model weights.
