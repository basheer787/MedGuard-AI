"""Train a research-only DenseNet121 on NIH ChestX-ray14 metadata.

The data owner must obtain the images/CSV and review the dataset terms. Patient-level
splits are mandatory; weak report labels are not clinical ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
          "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
          "Pleural_Thickening", "Hernia"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class ChestXrayDataset:
    def __init__(self, frame: pd.DataFrame, image_dir: Path, training: bool):
        from torchvision import transforms

        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        from PIL import Image

        row = self.frame.iloc[index]
        image = Image.open(self.image_dir / row["Image Index"]).convert("RGB")
        target = torch.tensor([row[label] for label in LABELS], dtype=torch.float32)
        return self.transform(image), target


def label_frame(csv_path: Path) -> pd.DataFrame:
    import pandas as pd

    frame = pd.read_csv(csv_path)
    required = {"Image Index", "Patient ID", "Finding Labels"}
    if not required.issubset(frame.columns):
        raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
    labels = frame["Finding Labels"].fillna("").str.split("|")
    for label in LABELS:
        frame[label] = labels.map(lambda values: int(label in values))
    return frame


def split_patients(frame: pd.DataFrame, seed: int = 42):
    from sklearn.model_selection import GroupShuffleSplit

    groups = frame["Patient ID"].astype(str).values
    first = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_val_idx, test_idx = next(first.split(frame, groups=groups))
    train_val = frame.iloc[train_val_idx]
    second = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=seed)
    train_rel, val_rel = next(second.split(train_val, groups=train_val["Patient ID"].astype(str).values))
    train, validation = train_val.iloc[train_rel], train_val.iloc[val_rel]
    assert set(train["Patient ID"]).isdisjoint(validation["Patient ID"])
    assert set(train["Patient ID"]).isdisjoint(frame.iloc[test_idx]["Patient ID"])
    assert set(validation["Patient ID"]).isdisjoint(frame.iloc[test_idx]["Patient ID"])
    return train, validation, frame.iloc[test_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/models/chestxray14_densenet121.pt"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Optional small CPU experiment limit")
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
    from torch.utils.data import DataLoader
    from torchvision import models

    torch.manual_seed(42)
    frame = label_frame(args.metadata)
    if args.limit > 0:
        frame = frame.groupby("Patient ID", group_keys=False).head(max(1, args.limit // max(1, frame["Patient ID"].nunique())))
    train, validation, test = split_patients(frame)
    train_loader = DataLoader(ChestXrayDataset(train, args.images, True), batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(ChestXrayDataset(validation, args.images, False), batch_size=args.batch_size, num_workers=0)
    test_loader = DataLoader(ChestXrayDataset(test, args.images, False), batch_size=args.batch_size, num_workers=0)

    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
    model.classifier = nn.Linear(model.classifier.in_features, len(LABELS))
    counts = torch.tensor(train[LABELS].sum(axis=0).values, dtype=torch.float32)
    pos_weight = (len(train) - counts) / counts.clamp(min=1)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    best = -1.0

    def scores(loader):
        model.eval()
        truth, probabilities = [], []
        with torch.no_grad():
            for images, targets in loader:
                probabilities.extend(torch.sigmoid(model(images)).cpu().numpy())
                truth.extend(targets.numpy())
        y_true, y_prob = np.asarray(truth), np.asarray(probabilities)
        y_pred = y_prob >= 0.5
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
        try:
            auc = roc_auc_score(y_true, y_prob, average=None)
            auc = [float(value) if np.isfinite(value) else None for value in auc]
        except ValueError:
            auc = [None] * len(LABELS)
        return {"per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                                       "f1": float(f1[i]), "roc_auc": auc[i]} for i, label in enumerate(LABELS)},
                "macro_f1": float(f1.mean()), "threshold": 0.5}

    for epoch in range(args.epochs):
        model.train()
        for images, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimizer.step()
        validation_metrics = scores(validation_loader)
        if validation_metrics["macro_f1"] > best:
            best = validation_metrics["macro_f1"]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "labels": LABELS, "architecture": "DenseNet121",
                        "input_size": 224, "normalization_mean": MEAN, "normalization_std": STD}, args.output)
    model.load_state_dict(torch.load(args.output, map_location="cpu", weights_only=True)["state_dict"])
    metrics = {"dataset": "NIH ChestX-ray14", "split": "patient-level grouped 70/10/20 approx",
               "train_images": len(train), "validation_images": len(validation), "test_images": len(test),
               "test": scores(test_loader), "labels_are_weak_report_labels": True}
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"checkpoint": str(args.output), "metrics": str(metrics_path),
                      "test_macro_f1": metrics["test"]["macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
