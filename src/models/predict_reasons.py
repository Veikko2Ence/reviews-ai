from pathlib import Path
import pickle

from src.data.preprocess import clean_text


MODEL_PATH = Path("artifacts/reasons_model.pkl")
VECTORIZER_PATH = Path("artifacts/reasons_vectorizer.pkl")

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


def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


def predict_reasons(text: str) -> list[str]:
    model, vectorizer = load_artifacts()

    cleaned = clean_text(text)
    text_vec = vectorizer.transform([cleaned])

    prediction = model.predict(text_vec)[0]

    predicted_reasons = [
        reason for reason, value in zip(REASONS, prediction) if value == 1
    ]

    return predicted_reasons


if __name__ == "__main__":
    test_texts = [
        "Провод сломался через два дня, качество ужасное, не советую",
        "Коробка приехала мятая, доставка долгая, товар грязный",
        "Цена завышена, ожидал намного лучшего качества",
        "Неудобно пользоваться, разъем плохо держится",
    ]

    for text in test_texts:
        reasons = predict_reasons(text)
        print(f"Текст: {text}")
        print(f"Причины: {reasons}")
        print("-" * 50)