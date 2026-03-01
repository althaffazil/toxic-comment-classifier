import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import Config


def load_data():
    df = pd.read_csv(Config.DATA_PATH)
    df["comment_text"] = df["comment_text"].fillna("")
    return df


def split_data(df):
    X = df["comment_text"]
    y = df[Config.TARGET_COLUMNS]

    return train_test_split(
        X,
        y,
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE
    )