import os
import joblib
from src.config import Config

MODEL_PATH = os.path.join(Config.MODEL_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(Config.MODEL_DIR, "vectorizer.pkl")


class ToxicityPredictor:

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)
        self.vectorizer = joblib.load(VECTORIZER_PATH)

    def predict(self, text):
        vec = self.vectorizer.transform([text])
        probs = self.model.predict_proba(vec)[0]

        return dict(zip(Config.TARGET_COLUMNS, probs))