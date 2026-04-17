from pathlib import Path
import pandas as pd


INPUT_PATH = Path("data/processed/real_reviews_balanced.csv")
OUTPUT_PATH = Path("data/processed/reviews_with_reasons.csv")


def extract_reasons(text: str) -> list:
    text = text.lower()

    reasons = []

    if any(word in text for word in ["не работает", "слом", "перестал"]):
        reasons.append("broken")

    if any(word in text for word in ["грязн", "б/у", "использован"]):
        reasons.append("dirty")

    if any(word in text for word in ["долго", "задерж", "ждал"]):
        reasons.append("delivery")

    if any(word in text for word in ["коробка", "упаковка", "мята"]):
        reasons.append("packaging")

    if any(word in text for word in ["качество", "дешев", "плох"]):
        reasons.append("quality")

    if any(word in text for word in ["не соответствует", "не такой", "ожидал"]):
        reasons.append("not_as_described")

    if any(word in text for word in ["дорого", "цена", "не стоит"]):
        reasons.append("price")

    if any(word in text for word in ["неудоб", "давит", "плохо сидит"]):
        reasons.append("usability")

    return reasons


def main():
    df = pd.read_csv(INPUT_PATH)

    # берём только негатив
    df = df[df["sentiment"] == "negative"].copy()

    df["reasons"] = df["review_text"].apply(extract_reasons)

    # убираем отзывы без причин
    df = df[df["reasons"].map(len) > 0]

    df.to_csv(OUTPUT_PATH, index=False)

    print("Сохранено:", OUTPUT_PATH)
    print("Размер:", df.shape)
    print(df.head())


if __name__ == "__main__":
    main()