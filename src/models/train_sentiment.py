from pathlib import Path
import pickle

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split

from src.data.preprocess import clean_text


DATA_PATH = Path("data/processed/large_reviews_prepared.csv")
MODEL_DIR = Path("artifacts")
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"


def get_text_column(df: pd.DataFrame) -> pd.Series:
    if "review_text_clean" in df.columns:
        return df["review_text_clean"].fillna("").astype(str)

    if "review_text" in df.columns:
        return df["review_text"].fillna("").astype(str).apply(clean_text)

    raise ValueError("В датасете нет ни 'review_text_clean', ни 'review_text'.")


def train_sentiment_model() -> None:
    df = pd.read_csv(DATA_PATH)

    if "sentiment" not in df.columns:
        raise ValueError("В датасете отсутствует колонка 'sentiment'.")

    X = get_text_column(df)
    y = df["sentiment"].fillna("").astype(str)

    valid_mask = (X.str.strip() != "") & (y.str.strip() != "")
    X = X[valid_mask]
    y = y[valid_mask]

    # Чтобы не считать cross-validation слишком долго на всём датасете,
    # берём случайную подвыборку
    sample_size = min(15000, len(X))
    sample_df = pd.DataFrame({"text": X, "sentiment": y}).sample(
        n=sample_size,
        random_state=42
    )

    X_sample = sample_df["text"]
    y_sample = sample_df["sentiment"]

    vectorizer_cv = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=20000
    )
    X_sample_vec = vectorizer_cv.fit_transform(X_sample)

    model_cv = LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )

    scores = cross_val_score(model_cv, X_sample_vec, y_sample, cv=5, n_jobs=None)

    print("=== Cross-validation on sample ===")
    print("Sample size:", sample_size)
    print("Scores:", scores)
    print("Mean accuracy:", scores.mean())
    print()

    # train/test report на той же подвыборке
    X_train, X_test, y_train, y_test = train_test_split(
        X_sample,
        y_sample,
        test_size=0.2,
        random_state=42,
        stratify=y_sample
    )

    vectorizer_eval = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=20000
    )

    X_train_vec = vectorizer_eval.fit_transform(X_train)
    X_test_vec = vectorizer_eval.transform(X_test)

    model_eval = LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )
    model_eval.fit(X_train_vec, y_train)

    y_pred = model_eval.predict(X_test_vec)

    print("=== Classification report ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("=== Confusion matrix ===")
    labels = ["negative", "neutral", "positive"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("labels:", labels)
    print(cm)
    print()

    # Финальная модель на всём датасете
    vectorizer_prod = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=30000
    )
    X_all_vec = vectorizer_prod.fit_transform(X)

    model_prod = LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )
    model_prod.fit(X_all_vec, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_prod, f)

    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer_prod, f)

    print(f"Модель сохранена: {MODEL_PATH}")
    print(f"Векторизатор сохранён: {VECTORIZER_PATH}")


if __name__ == "__main__":
    train_sentiment_model()