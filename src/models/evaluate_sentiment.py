from pathlib import Path
import pickle

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.data.preprocess import clean_text


DATA_PATH = Path("data/processed/real_reviews_balanced.csv")
MODEL_PATH = Path("artifacts/sentiment_model.pkl")
VECTORIZER_PATH = Path("artifacts/tfidf_vectorizer.pkl")


def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


def get_text_column(df: pd.DataFrame) -> pd.Series:
    if "review_text_clean" in df.columns:
        return df["review_text_clean"].fillna("").astype(str)

    if "review_text" in df.columns:
        return df["review_text"].fillna("").astype(str).apply(clean_text)

    raise ValueError("В датасете нет ни 'review_text_clean', ни 'review_text'.")


def evaluate_model() -> None:
    df = pd.read_csv(DATA_PATH)

    X = get_text_column(df)
    y = df["sentiment"].fillna("").astype(str)

    valid_mask = (X.str.strip() != "") & (y.str.strip() != "")
    df = df.loc[valid_mask].copy()
    X = X.loc[valid_mask]
    y = y.loc[valid_mask]

    X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
        X,
        y,
        df.index,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    model, vectorizer = load_artifacts()

    X_test_vec = vectorizer.transform(X_test)
    y_pred = model.predict(X_test_vec)

    print("=== Classification report ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("=== Confusion matrix ===")
    labels = ["negative", "neutral", "positive"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("labels:", labels)
    print(cm)
    print()

    results_df = df.loc[test_idx, ["review_text", "sentiment"]].copy()
    results_df["predicted"] = y_pred
    results_df["is_correct"] = results_df["sentiment"] == results_df["predicted"]

    print("=== Ошибки модели ===")
    mistakes = results_df[~results_df["is_correct"]]

    if mistakes.empty:
        print("Ошибок нет.")
    else:
        for i, row in enumerate(mistakes.itertuples(index=False), start=1):
            print(f"{i}.")
            print(f"Текст: {row.review_text}")
            print(f"Ожидалось: {row.sentiment}")
            print(f"Предсказано: {row.predicted}")
            print("-" * 50)


if __name__ == "__main__":
    evaluate_model()