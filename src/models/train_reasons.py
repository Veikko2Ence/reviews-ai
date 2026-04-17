from pathlib import Path
import pickle
import ast

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from src.data.preprocess import clean_text


DATA_PATH = Path("data/processed/reviews_with_reasons.csv")
MODEL_PATH = Path("artifacts/reasons_model.pkl")
VECTORIZER_PATH = Path("artifacts/reasons_vectorizer.pkl")


REASONS = [
    "quality",
    "broken",
    "delivery",
    "packaging",
    "dirty",
    "not_as_described",
    "price",
    "usability",
]


def parse_reasons(value):
    if isinstance(value, list):
        return value
    try:
        return ast.literal_eval(value)
    except:
        return []


def prepare_targets(df):
    for reason in REASONS:
        df[reason] = 0

    for i, row in df.iterrows():
        for r in row["reasons"]:
            if r in REASONS:
                df.at[i, r] = 1

    return df


def train():
    df = pd.read_csv(DATA_PATH)

    df["reasons"] = df["reasons"].apply(parse_reasons)

    # текст
    X = df["review_text"].fillna("").astype(str).apply(clean_text)

    # target
    df = prepare_targets(df)
    y = df[REASONS]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=5000
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = OneVsRestClassifier(
        LogisticRegression(max_iter=2000)
    )

    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)

    print("=== Classification report ===")
    print(classification_report(y_test, y_pred, target_names=REASONS))

    # сохранить
    MODEL_PATH.parent.mkdir(exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    print("Модель причин сохранена")


if __name__ == "__main__":
    train()