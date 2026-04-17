from pathlib import Path
import pandas as pd


DATA_PATH = Path("data/raw/reviews_sample.csv")
REQUIRED_COLUMNS = {"review_id", "product_name", "review_text", "sentiment"}


def load_reviews_csv(path: Path = DATA_PATH) -> pd.DataFrame:
    """Загружает CSV с отзывами и проверяет обязательные колонки."""
    df = pd.read_csv(path)

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"В CSV отсутствуют обязательные колонки: {sorted(missing_columns)}"
        )

    return df


if __name__ == "__main__":
    df = load_reviews_csv()
    print(df.head())
    print()
    print("Размер таблицы:", df.shape)
    print("Колонки:", list(df.columns))