"""Create a reproducible stratified sample of the six-language MARC review corpus.

The source splits are streamed and preserved. Review text is not committed to Git.
Stars 1-2 map to negative, 3 to neutral, and 4-5 to positive.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset


DATASET_ID = "Kingpandaaaa/amazon_reviews_multi"
LANGUAGES = {"en": "English", "de": "German", "es": "Spanish",
             "fr": "French", "ja": "Japanese", "zh": "Chinese"}
SPLITS = {"train": 500, "validation": 200, "test": 500}


def sentiment_from_stars(stars: int) -> str:
    if stars in (1, 2):
        return "negative"
    if stars == 3:
        return "neutral"
    if stars in (4, 5):
        return "positive"
    raise ValueError(f"Unexpected star rating: {stars}")


def stratified_sample(dataset, per_star: int, seed: int, language: str, split: str) -> list[dict]:
    rng = random.Random(f"{seed}:{language}:{split}")
    selected: dict[int, list[dict]] = {star: [] for star in range(1, 6)}
    seen: dict[int, int] = {star: 0 for star in range(1, 6)}
    for record in dataset:
        stars = int(record["stars"])
        if stars not in selected:
            continue
        seen[stars] += 1
        row = {"text": str(record["review_body"] or "").strip(),
               "stars": stars, "language": language, "split": split}
        if not row["text"]:
            continue
        bucket = selected[stars]
        if len(bucket) < per_star:
            bucket.append(row)
        else:
            replacement = rng.randrange(seen[stars])
            if replacement < per_star:
                bucket[replacement] = row
    return [row for star in range(1, 6) for row in selected[star]]


def download(output: Path, languages: list[str], caps: dict[str, int], seed: int = 42) -> dict:
    rows = []
    for language in languages:
        if language not in LANGUAGES:
            raise ValueError(f"Unsupported language {language!r}; choose from {', '.join(LANGUAGES)}")
        for split in ("train", "validation", "test"):
            print(f"Streaming {LANGUAGES[language]} {split} split…", flush=True)
            source = load_dataset(DATASET_ID, language, split=split, streaming=True)
            rows.extend(stratified_sample(source, caps[split], seed, language, split))

    frame = pd.DataFrame(rows, columns=["text", "stars", "language", "split"])
    if frame.empty:
        raise ValueError("The dataset download returned no reviews.")
    frame["label"] = frame["stars"].map(sentiment_from_stars)
    frame = frame[["text", "label", "stars", "language", "split"]]
    duplicate_rows = int(frame["text"].duplicated(keep="first").sum())
    if duplicate_rows:
        # Preserve the official assignment while preventing exact text leakage.
        frame = frame.drop_duplicates(subset="text", keep="first")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8")
    manifest = {
        "dataset_id": DATASET_ID,
        "upstream_corpus": "The Multilingual Amazon Reviews Corpus (MARC), Keung et al., EMNLP 2020",
        "languages": {code: LANGUAGES[code] for code in languages},
        "source_splits_preserved": True,
        "sample_method": "Reservoir sample stratified by each 1–5 star rating; fixed seed",
        "per_star_caps": caps,
        "seed": seed,
        "label_map": {"1-2": "negative", "3": "neutral", "4-5": "positive"},
        "dropped_duplicate_rows": duplicate_rows,
        "split_sizes": {str(k): int(v) for k, v in frame["split"].value_counts().items()},
        "rows": len(frame),
        "output": output.name,
        "data_terms": "Amazon Open Data corpus; research/non-commercial terms apply. Consult the upstream dataset terms before use or redistribution.",
        "source": "https://www.amazon.science/publications/the-multilingual-amazon-reviews-corpus",
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES,
                        default=list(LANGUAGES))
    parser.add_argument("--train-per-star", type=int, default=SPLITS["train"])
    parser.add_argument("--validation-per-star", type=int, default=SPLITS["validation"])
    parser.add_argument("--test-per-star", type=int, default=SPLITS["test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=Path("datasets/processed/customer_reviews_multilingual.csv"))
    args = parser.parse_args()
    caps = {"train": args.train_per_star, "validation": args.validation_per_star,
            "test": args.test_per_star}
    if any(value < 1 for value in caps.values()):
        parser.error("sample caps must be positive integers")
    download(args.output, args.languages, caps, args.seed)


if __name__ == "__main__":
    main()
