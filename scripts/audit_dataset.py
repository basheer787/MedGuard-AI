"""Audit a labeled feedback CSV without changing or redistributing the source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def audit(path: Path, text_column: str, label_column: str | None) -> dict:
    frame = pd.read_csv(path)
    if text_column not in frame:
        raise ValueError(f"Missing text column {text_column!r}; available: {list(frame.columns)}")
    texts = frame[text_column].fillna("").astype(str).str.strip()
    result = {
        "file": path.name,
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "missing_text": int(frame[text_column].isna().sum()),
        "blank_text": int((texts == "").sum()),
        "duplicate_text_rows": int(texts.duplicated(keep="first").sum()),
        "text_length_chars": {
            "min": int(texts.str.len().min()) if len(texts) else 0,
            "median": float(texts.str.len().median()) if len(texts) else 0,
            "max": int(texts.str.len().max()) if len(texts) else 0,
        },
    }
    if label_column:
        if label_column not in frame:
            raise ValueError(f"Missing label column {label_column!r}; available: {list(frame.columns)}")
        result["missing_labels"] = int(frame[label_column].isna().sum())
        result["label_counts"] = {str(k): int(v) for k, v in frame[label_column].value_counts(dropna=False).items()}
        result["label_proportions"] = {str(k): round(float(v), 4) for k, v in frame[label_column].value_counts(normalize=True, dropna=False).items()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--text-column", default="feedback_text")
    parser.add_argument("--label-column", default="sentiment")
    parser.add_argument("--output", type=Path, default=Path("reports/dataset_audit.json"))
    args = parser.parse_args()
    report = audit(args.csv, args.text_column, args.label_column)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
