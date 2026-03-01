import os
import torch


class Config:

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "train.csv")

    MODEL_DIR_BASELINE = os.path.join(BASE_DIR, "models", "baseline")
    MODEL_DIR_TRANSFORMER = os.path.join(BASE_DIR, "models", "transformer")

    TARGET_COLUMNS = [
        "toxic",
        "severe_toxic",
        "obscene",
        "threat",
        "insult",
        "identity_hate"
    ]

    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    # Baseline
    TFIDF_MAX_FEATURES = 150000

    # Transformer
    MODEL_NAME = "distilbert-base-uncased"
    MAX_LENGTH = 128
    BATCH_SIZE = 8
    GRADIENT_ACCUMULATION_STEPS = 2
    EPOCHS = 2
    LEARNING_RATE = 2e-5

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")