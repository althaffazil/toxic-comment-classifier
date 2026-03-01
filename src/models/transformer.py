import torch.nn as nn
from transformers import AutoModel
from src.config import Config


class ToxicClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(Config.MODEL_NAME)
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_size, len(Config.TARGET_COLUMNS))

    def forward(self, input_ids, attention_mask):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_token = outputs.last_hidden_state[:, 0]
        x = self.dropout(cls_token)
        logits = self.classifier(x)

        return logits