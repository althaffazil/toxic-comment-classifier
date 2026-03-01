import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from src.config import Config
from src.models.transformer import ToxicClassifier
from src.data.dataset import ToxicDataset
from src.evaluation.transformer_metrics import evaluate_transformer


def train_transformer(X_train, X_test, y_train, y_test):

    os.makedirs(Config.MODEL_DIR_TRANSFORMER, exist_ok=True)

    device = Config.DEVICE
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)

    train_dataset = ToxicDataset(
        X_train, y_train, tokenizer, Config.MAX_LENGTH
    )

    test_dataset = ToxicDataset(
        X_test, y_test, tokenizer, Config.MAX_LENGTH
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE
    )

    model = ToxicClassifier().to(device)

    optimizer = AdamW(model.parameters(), lr=Config.LEARNING_RATE)
    criterion = torch.nn.BCEWithLogitsLoss()
    scaler = GradScaler()

    for epoch in range(Config.EPOCHS):

        model.train()
        total_loss = 0.0

        optimizer.zero_grad()

        for step, batch in enumerate(tqdm(train_loader)):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast():
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                loss = loss / Config.GRADIENT_ACCUMULATION_STEPS

            scaler.scale(loss).backward()

            if (step + 1) % Config.GRADIENT_ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"\nEpoch {epoch + 1} Loss: {avg_loss:.4f}")

        scores, macro_auc = evaluate_transformer(
            model, test_loader, device
        )

        print("Validation ROC-AUC:")
        for k, v in scores.items():
            print(f"{k}: {v:.4f}")
        print(f"Macro ROC-AUC: {macro_auc:.4f}\n")

    # ----------------------------
    # SAVE EVERYTHING FOR DOCKER
    # ----------------------------

    # Save model weights
    torch.save(
        model.state_dict(),
        os.path.join(Config.MODEL_DIR_TRANSFORMER, "model.pt")
    )

    # Save tokenizer files
    tokenizer.save_pretrained(Config.MODEL_DIR_TRANSFORMER)

    # Save model config (CRITICAL for offline loading)
    model.encoder.config.save_pretrained(Config.MODEL_DIR_TRANSFORMER)

    print("Transformer model + tokenizer + config saved successfully.")