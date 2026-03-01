import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from src.config import Config


def evaluate_transformer(model, dataloader, device):

    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids, attention_mask)
            probs = torch.sigmoid(outputs)

            all_preds.append(probs.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    scores = {}

    for i, col in enumerate(Config.TARGET_COLUMNS):
        scores[col] = roc_auc_score(all_labels[:, i], all_preds[:, i])

    macro_auc = np.mean(list(scores.values()))

    return scores, macro_auc