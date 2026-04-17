from pathlib import Path
import pandas as pd


DATA_PATH = Path("data/processed/reviews_sample_cleaned.csv")


def main() -> None:
    df = pd.read_csv(DATA_PATH)

    print("=== Общая информация ===")
    print("Размер:", df.shape)
    print("Уникальных review_text:", df["review_text"].nunique())
    print("Уникальных review_text_clean:", df["review_text_clean"].nunique())
    print()

    print("=== Распределение классов ===")
    print(df["sentiment"].value_counts())
    print()

    print("=== Полные дубликаты review_text_clean ===")
    dup_mask = df["review_text_clean"].duplicated(keep=False)
    dups = df.loc[dup_mask, ["review_text", "review_text_clean", "sentiment"]].sort_values("review_text_clean")

    if dups.empty:
        print("Полных дубликатов нет.")
    else:
        print(dups.to_string(index=False))
    print()

    print("=== Дубликаты review_text_clean с разными метками ===")
    grouped = df.groupby("review_text_clean")["sentiment"].nunique()
    conflicting = grouped[grouped > 1]

    if conflicting.empty:
        print("Конфликтующих дубликатов нет.")
    else:
        bad_texts = conflicting.index.tolist()
        print(df[df["review_text_clean"].isin(bad_texts)][["review_text", "review_text_clean", "sentiment"]].to_string(index=False))


if __name__ == "__main__":
    main()