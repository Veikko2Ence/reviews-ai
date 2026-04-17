from pathlib import Path
import pandas as pd


DATA_PATH = Path("data/processed/real_reviews_balanced.csv")


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    print("=== Размер датасета ===")
    print(df.shape)
    print()

    print("=== Колонки ===")
    print(list(df.columns))
    print()

    print("=== Распределение классов ===")
    print(df["sentiment"].value_counts())
    print()

    for label in ["positive", "neutral", "negative"]:
        print(f"=== Примеры класса: {label} ===")
        samples = df[df["sentiment"] == label]["review_text"].head(5)
        for i, text in enumerate(samples, start=1):
            print(f"{i}. {text}")
        print()


if __name__ == "__main__":
    main()