from pathlib import Path
import pandas as pd


SOURCE_PATH = Path("data/raw/real_reviews.csv")
OUTPUT_PATH = Path("data/processed/real_reviews_balanced.csv")

TARGET_LANGUAGE = "russian"
SAMPLES_PER_CLASS = 3000
RANDOM_STATE = 42


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def build_review_text(row: pd.Series) -> str:
    parts = []

    text = normalize_text(row.get("text"))
    plus = normalize_text(row.get("plus"))
    minus = normalize_text(row.get("minus"))

    if text:
        parts.append(text)

    if plus:
        parts.append(f"Плюсы: {plus}")

    if minus:
        parts.append(f"Минусы: {minus}")

    return " ".join(parts).strip()


def rating_to_sentiment(rating: float) -> str | None:
    if pd.isna(rating):
        return None

    try:
        rating = float(rating)
    except (TypeError, ValueError):
        return None

    if rating in (1.0, 2.0):
        return "negative"
    if rating == 3.0:
        return "neutral"
    if rating in (4.0, 5.0):
        return "positive"

    return None


def prepare_real_dataset() -> None:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(
            f"Файл не найден: {SOURCE_PATH}\n"
            "Переименуй загруженный датасет в data/raw/real_reviews.csv"
        )

    df = pd.read_csv(SOURCE_PATH)

    required_columns = {"text", "plus", "minus", "language", "rating"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"В датасете нет обязательных колонок: {sorted(missing_columns)}"
        )

    print("=== Исходный датасет ===")
    print("Размер:", df.shape)
    print()

    # 1. Оставляем только русский
    df = df[df["language"] == TARGET_LANGUAGE].copy()

    print("=== После фильтрации по языку ===")
    print("Размер:", df.shape)
    print()

    # 2. Строим единый текст отзыва
    df["review_text"] = df.apply(build_review_text, axis=1)

    # 3. Переводим rating -> sentiment
    df["sentiment"] = df["rating"].apply(rating_to_sentiment)

    # 4. Удаляем пустые и неразмеченные строки
    df["review_text"] = df["review_text"].fillna("").astype(str).str.strip()
    df = df[(df["review_text"] != "") & (df["sentiment"].notna())].copy()

    # 5. Удаляем дубликаты по тексту
    df = df.drop_duplicates(subset=["review_text"]).copy()

    print("=== После очистки ===")
    print("Размер:", df.shape)
    print()
    print("Распределение sentiment до балансировки:")
    print(df["sentiment"].value_counts())
    print()

    # 6. Балансируем классы
    balanced_parts = []
    for sentiment in ["positive", "neutral", "negative"]:
        part = df[df["sentiment"] == sentiment].copy()

        if len(part) < SAMPLES_PER_CLASS:
            print(
                f"Внимание: для класса '{sentiment}' всего {len(part)} строк. "
                f"Берём всё, что есть."
            )
            sampled = part
        else:
            sampled = part.sample(
                n=SAMPLES_PER_CLASS,
                random_state=RANDOM_STATE
            )

        balanced_parts.append(sampled)

    result = pd.concat(balanced_parts, ignore_index=True)
    result = result.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # 7. Добавляем review_id
    result["review_id"] = range(1, len(result) + 1)

    # 8. Оставляем только нужные колонки
    result = result[["review_id", "review_text", "sentiment", "rating", "language"]]

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("=== Готовый датасет ===")
    print("Сохранён в:", OUTPUT_PATH)
    print("Размер:", result.shape)
    print()
    print("Распределение sentiment после балансировки:")
    print(result["sentiment"].value_counts())
    print()
    print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    prepare_real_dataset()