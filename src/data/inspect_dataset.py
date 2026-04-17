import pandas as pd
from pathlib import Path


DATA_PATH = Path("data/processed/reviews_sample_cleaned.csv")


def inspect_dataset() -> None:
    df = pd.read_csv(DATA_PATH)

    print("=== Размер датасета ===")
    print(df.shape)
    print()

    print("=== Распределение классов ===")
    print(df["sentiment"].value_counts())
    print()

    for label in ["positive", "neutral", "negative"]:
        print(f"=== Примеры класса: {label} ===")
        samples = df[df["sentiment"] == label]["review_text"].head(10)
        for i, text in enumerate(samples, start=1):
            print(f"{i}. {text}")
        print()


if __name__ == "__main__":
    inspect_dataset()