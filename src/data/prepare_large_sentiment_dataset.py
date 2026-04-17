from pathlib import Path
import pandas as pd


SOURCE_PATH = Path("data/raw/large_reviews.csv")
OUTPUT_PATH = Path("data/processed/large_reviews_prepared.csv")


def normalize_sentiment(value: str) -> str:
    value = str(value).strip().lower()

    if value == "neautral":
        return "neutral"

    return value


def main() -> None:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"Файл не найден: {SOURCE_PATH}\n"
            "Переименуй загруженный датасет в data/raw/large_reviews.csv"
        )

    df = pd.read_csv(SOURCE_PATH, sep="\t")

    required_columns = {"review", "sentiment"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"В датасете нет обязательных колонок: {sorted(missing_columns)}"
        )

    print("=== Исходный датасет ===")
    print("Размер:", df.shape)
    print()

    df["review"] = df["review"].fillna("").astype(str).str.strip()
    df["sentiment"] = df["sentiment"].apply(normalize_sentiment)

    df = df[df["review"] != ""].copy()
    df = df[df["sentiment"].isin(["negative", "neutral", "positive"])].copy()
    df = df.drop_duplicates(subset=["review"]).copy()

    df["review_id"] = range(1, len(df) + 1)

    df = df.rename(columns={"review": "review_text"})
    df = df[["review_id", "review_text", "sentiment"]]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("=== Готовый датасет ===")
    print("Сохранён в:", OUTPUT_PATH)
    print("Размер:", df.shape)
    print()
    print(df["sentiment"].value_counts())
    print()
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()