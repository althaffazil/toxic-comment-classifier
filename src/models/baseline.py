from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier


def build_model():
    model = OneVsRestClassifier(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1
        )
    )
    return model