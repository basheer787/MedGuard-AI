# Model and data documentation

This is a research selection record, not a claim that any model has been validated on this project's target data. Recheck each card and license before distribution or deployment.

| Component | Candidate | Evidence / status | Limitation |
|---|---|---|---|
| Sentiment baseline | Character TF-IDF + balanced Logistic Regression | Tweet baseline uses the official Cardiff train split. Review-domain baseline is trained on sampled MARC reviews in English, German, Spanish, French, Japanese, and Chinese. | Inference routes by language/evaluation coverage; do not describe either domain's scores as universal validation. |
| Modern comparison | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Frozen embeddings + attention-mask mean pooling + Logistic Regression trained separately on tweet and sampled review train splits; Apache-2.0 model card. Revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. | The transformer is not fine-tuned for sentiment. Review results cover six MARC languages and use star-derived labels. Other languages require English MT inference and are not validated end-to-end. |
| Translation | `Helsinki-NLP/opus-mt-mul-en` | Implemented as an optional local multilingual-to-English Marian/OPUS-MT model; model card lists 120 languages and Apache-2.0. | Quality still needs human-reference evaluation on the project's languages and customer-feedback texts. Model weights download on first use. |
| Language ID | Unicode script hints + `langdetect`; optional fastText `lid.176` | Implemented; `langdetect` is in core requirements, while fastText weights need separate acquisition. | Script hints identify writing systems and can be ambiguous for languages sharing a script; detection does not mean sentiment quality has been measured for that language. |
| Emotion | Multilingual emotion model to be selected after evaluation | No checkpoint selected. | Labels such as frustration/disappointment/satisfaction may not align with a model's taxonomy. Do not surface unsupported labels as predictions. |
| Topics | TF-IDF + KMeans | Implemented as an exploratory baseline. | Topic labels are generated from terms and require human interpretation; clusters are not ground truth. |
| Aspect sentiment | Sentence/aspect extraction with sentiment baseline, then labeled evaluation | Planned experiment. | Fixed aspect lexicons are only a baseline and can miss implicit aspects or negation. |

## Initial sentiment dataset

Candidate selected for the first experiment: [`cardiffnlp/tweet_sentiment_multilingual`](https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual). Its card specifies eight languages (Arabic, English, French, German, Hindi, Italian, Portuguese, Spanish), labels negative/neutral/positive, and fixed train/validation/test splits. The selected English, Hindi, Spanish configs were downloaded and audited: 9,099 total examples with 1,839 train / 324 validation / 870 test per language in the downloaded revision. The card states CC-BY-3.0 and requires compliance with Twitter Terms of Service and Twitter API Terms. This is a small Twitter sentiment benchmark, not customer-review data. It supports an initial multilingual benchmark, not claims about Telugu, Tamil, Kannada, Malayalam, or customer feedback domain performance. Attribute the source and follow its terms; do not redistribute raw examples in the repository.

The additional customer-review experiment uses a data-file mirror of the Multilingual Amazon Reviews Corpus (MARC), upstream authored by Keung et al. (EMNLP 2020). This selected sample is not an open-ended commercial license: follow the corpus's research/non-commercial terms, cite the upstream corpus, and do not redistribute the sampled rows or review text as a dataset. The sample covers English, German, Spanish, French, Japanese, and Chinese, not Hindi or Telugu.

## Modern embedding comparison candidate

The modern classifier uses [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), a multilingual sentence-embedding checkpoint. The upstream model card lists 50 languages and Apache-2.0. The experiment freezes its transformer weights, mean-pools final token states with the attention mask, L2-normalizes embeddings, and fits a Logistic Regression head using training data only. This is an embedding-based classifier comparison, not transformer fine-tuning. Tweet and review experiments have separate classifier bundles and held-out reports. Recheck the model card and license before redistribution.

## Experiment policy

Pin model revisions after selecting checkpoints, record package versions, random seeds, split identifiers and class counts, and save measured metrics as generated artifacts. Do not train/evaluate on the test set during model selection.
