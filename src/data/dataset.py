from pathlib import Path

from src.data.load_data import load_reviews_csv
from src.data.preprocess import clean_text


OUTPUT_PATH = Path("data/processed/reviews_sample_cleaned.csv")


def prepare_dataset() -> None:
    """Готовит очищенную версию датасета и сохраняет её в processed."""
    df = load_reviews_csv()
    df["review_text_clean"] = df["review_text"].apply(clean_text)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("Датасет подготовлен.")
    print("Сохранено в:", OUTPUT_PATH)
    print()
    print(df[["review_text", "review_text_clean", "sentiment"]].head())


if __name__ == "__main__":
    prepare_dataset()