from sklearn.feature_extraction.text import TfidfVectorizer
from src.config import Config


def build_vectorizer():
    vectorizer = TfidfVectorizer(
        max_features=Config.TFIDF_MAX_FEATURES,
        ngram_range=(1, 2),
        stop_words="english",
        lowercase=True
    )
    return vectorizer