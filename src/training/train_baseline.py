import os
import joblib
from src.config import Config
from src.features.tfidf import build_vectorizer
from src.models.baseline import build_model
from src.evaluation.metrics import compute_roc_auc


def train(X_train, X_test, y_train, y_test):

    os.makedirs(Config.MODEL_DIR, exist_ok=True)

    # Vectorizer
    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)

    # Model
    model = build_model()
    model.fit(X_train_vec, y_train)

    # Save artifacts
    joblib.dump(model, os.path.join(Config.MODEL_DIR, "model.pkl"))
    joblib.dump(vectorizer, os.path.join(Config.MODEL_DIR, "vectorizer.pkl"))

    # Evaluate
    scores, macro_auc = compute_roc_auc(
        model, vectorizer, X_test, y_test
    )

    return scores, macro_auc