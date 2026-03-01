import os
import torch
from transformers import AutoTokenizer
from src.models.transformer import ToxicClassifier
from src.config import Config


class TransformerPredictor:

    def __init__(self):

        self.device = Config.DEVICE

        model_path = os.path.join(
            Config.MODEL_DIR_TRANSFORMER,
            "model.pt"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            Config.MODEL_DIR_TRANSFORMER
        )

        self.model = ToxicClassifier()
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device)
        )

        self.model.to(self.device)
        self.model.eval()

        print(f"Loaded Transformer on {self.device}")

    def predict(self, text):

        encoding = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=Config.MAX_LENGTH,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probs = torch.sigmoid(outputs).cpu().numpy()[0]

        return dict(zip(Config.TARGET_COLUMNS, probs))