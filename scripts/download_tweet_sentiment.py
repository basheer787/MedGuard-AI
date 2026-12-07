"""Download the small Cardiff NLP multilingual tweet sentiment benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
import pandas as pd


DATASET_ID = "cardiffnlp/tweet_sentiment_multilingual"
LANGUAGES = ("english", "hindi", "spanish", "french", "german", "italian", "portuguese", "arabic")
LABELS = {0: "negative", 1: "neutral", 2: "positive"}


def download(output: Path, languages: list[str]) -> None:
    frames = []
    for language in languages:
        if language not in LANGUAGES:
            raise ValueError(f"Unsupported config {language!r}. Choose from {', '.join(LANGUAGES)}")
        split_data = load_dataset(DATASET_ID, language)
        for split_name in ("train", "validation", "test"):
            frame = split_data[split_name].to_pandas()
            frame["label"] = frame["label"].map(LABELS)
            frame["language"] = language
            frame["split"] = split_name
            frames.append(frame[["text", "label", "language", "split"]])
    result = pd.concat(frames, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8")
    manifest = {
        "dataset_id": DATASET_ID,
        "languages": languages,
        "source_splits_preserved": True,
        "label_map": LABELS,
        "license": "CC-BY-3.0; comply with Twitter Terms of Service and Twitter API Terms",
        "citation": "Barbieri et al. (2022), XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond, LREC.",
        "rows": len(result),
        "output": output.name,
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", default=list(LANGUAGES), choices=LANGUAGES)
    parser.add_argument("--output", type=Path, default=Path("datasets/processed/tweet_sentiment_multilingual.csv"))
    args = parser.parse_args()
    download(args.output, args.languages)


if __name__ == "__main__":
    main()
