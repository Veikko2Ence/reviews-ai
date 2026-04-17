from pathlib import Path
import ast
import pandas as pd


DATA_PATH = Path("data/processed/reviews_with_reasons.csv")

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
    if pd.isna(value):
        return []
    try:
        return ast.literal_eval(value)
    except Exception:
        return []


def main():
    df = pd.read_csv(DATA_PATH)

    df["reasons"] = df["reasons"].apply(parse_reasons)

    print("=== Размер датасета ===")
    print(df.shape)
    print()

    print("=== Примеры ===")
    print(df[["review_text", "reasons"]].head(10).to_string(index=False))
    print()

    print("=== Частоты причин ===")
    counts = {reason: 0 for reason in REASONS}
    for reasons in df["reasons"]:
        for reason in reasons:
            if reason in counts:
                counts[reason] += 1

    for reason, count in counts.items():
        print(f"{reason}: {count}")


if __name__ == "__main__":
    main()