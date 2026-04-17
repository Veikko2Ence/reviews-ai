from pathlib import Path
import pickle

from src.data.preprocess import clean_text


MODEL_PATH = Path("artifacts/sentiment_model.pkl")
VECTORIZER_PATH = Path("artifacts/tfidf_vectorizer.pkl")


def load_artifacts():
    """Загружает обученную модель и TF-IDF векторизатор."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(f"Векторизатор не найден: {VECTORIZER_PATH}")

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


def predict_sentiment(text: str) -> str:
    """Предсказывает тональность одного текста."""
    model, vectorizer = load_artifacts()

    cleaned_text = clean_text(text)
    text_vector = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_vector)[0]

    return prediction


if __name__ == "__main__":
    test_texts = [
        "Очень классный товар, всем советую",
        "Ну такое, пользоваться можно",
        "Полный ужас, сломалось сразу"
    ]

    for text in test_texts:
        sentiment = predict_sentiment(text)
        print(f"Текст: {text}")
        print(f"Предсказание: {sentiment}")
        print("-" * 40)