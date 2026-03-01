from sklearn.metrics import roc_auc_score
import numpy as np


def compute_roc_auc(model, vectorizer, X_test, y_test):

    X_test_vec = vectorizer.transform(X_test)
    probs = model.predict_proba(X_test_vec)

    scores = {}

    for idx, column in enumerate(y_test.columns):
        score = roc_auc_score(y_test.iloc[:, idx], probs[:, idx])
        scores[column] = score

    macro_auc = np.mean(list(scores.values()))

    return scores, macro_auc