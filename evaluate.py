import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from dataset import ParquetBatches
from models.deepfm import DeepFM
from models.dlrm import DLRM


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    metadata = json.loads(
        Path("data/metadata/preprocessing.json").read_text(encoding="utf-8")
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

    model_class = {"deepfm": DeepFM, "dlrm": DLRM}[checkpoint["model_name"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_class(checkpoint["cardinalities"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()

    batches = ParquetBatches(metadata["splits"]["valid"], metadata, batch_size=2048)
    all_logits, all_labels = [], []
    loss_total = torch.zeros((), dtype=torch.float64, device=device)

    print(f"Evaluating {checkpoint['model_name']} epoch {checkpoint['epoch']} on {device}")

    for dense, categories, labels in batches:
        logits = model(dense.to(device), categories.to(device))
        loss_total += F.binary_cross_entropy_with_logits(
            logits, labels.to(device), reduction="sum"
        )
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.numpy())

    logits = np.concatenate(all_logits)
    labels = np.concatenate(all_labels)
    accuracy = ((logits >= 0) == labels).mean()

    print(f"Validation rows:   {len(labels):,}")
    print(f"Log loss:          {loss_total.item() / len(labels):.4f}")
    print(f"ROC-AUC:           {roc_auc_score(labels, logits):.4f}")
    print(f"Average precision: {average_precision_score(labels, logits):.4f}")
    print(f"Accuracy at 0.5:   {accuracy:.2%}")


if __name__ == "__main__":
    main()
