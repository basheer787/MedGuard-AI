"""Train/evaluate the CPU-sized Phase 3 ABSA and emotion models.

Datasets live under datasets/processed/phase3 (gitignored). See docs/PHASE3_MODELS.md
for sources, licenses, and interpretation limits.
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "datasets/processed/phase3"
ARTIFACTS = ROOT / "artifacts"
LABELS = {"1": "anger", "2": "anticipation", "3": "disgust", "4": "fear",
          "5": "joy", "6": "sadness", "7": "surprise", "8": "trust"}


def parse_mabsa(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "####" not in line:
            continue
        text, raw = line.split("####", 1)
        try:
            triplets = ast.literal_eval(raw)
        except (SyntaxError, ValueError):
            continue
        for triplet in triplets:
            if len(triplet) == 3 and triplet[0] != "NULL":
                rows.append({"text": text.strip(), "term": str(triplet[0]).strip(),
                             "category": str(triplet[1]).strip(), "sentiment": str(triplet[2]).strip()})
    return rows


def train_absa() -> dict:
    from backend.nlp.absa import _find_spans
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "absa").mkdir(exist_ok=True)
    report = {}
    for lang in ("en", "hi"):
        train = parse_mabsa(DATA / f"mabsa_restaurant_{lang}_train.txt")
        test = parse_mabsa(DATA / f"mabsa_restaurant_{lang}_test.txt")
        terms_by_value = {}
        for row in train:
            # One surface form may have multiple categories; retain its most common category.
            key = row["term"].casefold()
            entry = terms_by_value.setdefault(key, {"term": row["term"], "categories": defaultdict(int)})
            entry["categories"][row["category"]] += 1
        terms = [{"term": item["term"], "category": max(item["categories"], key=item["categories"].get)}
                 for item in terms_by_value.values()]
        train_x = [f"{r['text']} [ASPECT] {r['term']}" for r in train]
        clf = Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                                                  max_features=250_000, sublinear_tf=True)),
                        ("classifier", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))])
        clf.fit(train_x, [r["sentiment"] for r in train])
        bundle = {"classifier": clf, "terms": terms, "language": lang,
                  "source": "M-ABSA restaurant domain; train split"}
        joblib.dump(bundle, ARTIFACTS / "absa" / f"{lang}.joblib", compress=3)

        gold_pairs = [f"{r['text']} [ASPECT] {r['term']}" for r in test]
        y_true = [r["sentiment"] for r in test]
        y_pred = clf.predict(gold_pairs)
        # End-to-end strict triplet score: exact aspect string and category match, plus sentiment.
        gold_triplets = set((r["text"], r["term"].casefold(), r["category"], r["sentiment"]) for r in test)
        predicted_triplets = set()
        for text in dict.fromkeys(r["text"] for r in test):
            gold_text_rows = [r for r in test if r["text"] == text]
            spans = _find_spans(text, terms)
            for span in spans:
                sentiment = clf.predict([f"{text} [ASPECT] {span['term']}"])[0]
                predicted_triplets.add((text, span["term"].casefold(), span["category"], str(sentiment)))
        tp = len(gold_triplets & predicted_triplets)
        precision = tp / max(1, len(predicted_triplets))
        recall = tp / max(1, len(gold_triplets))
        report[lang] = {
            "train_triplets": len(train), "test_triplets": len(test),
            "gold_aspect_polarity_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "gold_aspect_polarity_accuracy": round(float(np.mean(np.array(y_true) == y_pred)), 4),
            "end_to_end_strict_triplet_precision": round(precision, 4),
            "end_to_end_strict_triplet_recall": round(recall, 4),
            "end_to_end_strict_triplet_f1": round(2 * precision * recall / max(1e-12, precision + recall), 4),
            "note": "Gold-aspect polarity isolates polarity classification; strict triplet scores include exact lexicon term matching and category.",
        }
    return report


def parse_xed(path: Path) -> list[tuple[str, set[str]]]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        bits = line.split("\t")
        if len(bits) < 2 or not bits[0].strip():
            continue
        labels = {LABELS[item.strip()] for item in bits[1].split(",") if item.strip() in LABELS}
        if labels:
            rows.append((bits[0].strip(), labels))
    return rows


def train_emotion() -> dict:
    rows_by_lang = {"en": parse_xed(DATA / "xed_en.tsv"),
                    **{lang: parse_xed(DATA / f"xed_{lang}.tsv") for lang in ("de", "es", "fr")}}
    all_text, all_y, all_lang = [], [], []
    for lang, rows in rows_by_lang.items():
        all_text.extend(text for text, _ in rows)
        all_y.extend([[int(label in labels) for label in LABELS.values()] for _, labels in rows])
        all_lang.extend([lang] * len(rows))
    indices = np.arange(len(all_text))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)
    model = Pipeline([("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                                                 max_features=300_000, sublinear_tf=True)),
                      ("classifier", OneVsRestClassifier(LinearSVC(class_weight="balanced", random_state=42)))])
    model.fit([all_text[i] for i in train_idx], np.asarray(all_y)[train_idx])
    predictions = model.predict([all_text[i] for i in test_idx])
    truth = np.asarray(all_y)[test_idx]
    langs = np.asarray(all_lang)[test_idx]
    report = {"train_rows": len(train_idx), "test_rows": len(test_idx),
              "micro_f1": round(float(f1_score(truth, predictions, average="micro", zero_division=0)), 4),
              "macro_f1": round(float(f1_score(truth, predictions, average="macro", zero_division=0)), 4),
              "labels": list(LABELS.values()), "per_language": {}}
    for lang in rows_by_lang:
        mask = langs == lang
        report["per_language"][lang] = {"test_rows": int(mask.sum()),
            "micro_f1": round(float(f1_score(truth[mask], predictions[mask], average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(truth[mask], predictions[mask], average="macro", zero_division=0)), 4)}
    report["note"] = "Random 80/20 sentence split after combining XED English annotations and German/Spanish/French label projections. Non-English subtitle projections are not human customer-review annotations. Scores are this local run, not XED paper scores."
    joblib.dump(model, ARTIFACTS / "emotion_xed.joblib", compress=3)
    return report


def main() -> None:
    result = {"absa": train_absa(), "emotion": train_emotion(),
              "seed": 42, "data_dir": "datasets/processed/phase3"}
    out = ROOT / "reports/phase3_evaluation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
