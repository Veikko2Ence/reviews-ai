from src.models.predict_sentiment import predict_sentiment
from src.models.predict_reasons import predict_reasons


def analyze_review(text: str) -> dict:
    raw_sentiment = predict_sentiment(text)

    # positive не трогаем вообще
    if raw_sentiment == "positive":
        return {
            "text": text,
            "sentiment": "positive",
            "raw_sentiment": "positive",
            "reasons": []
        }

    # negative: сразу ищем причины
    if raw_sentiment == "negative":
        reasons = predict_reasons(text)
        return {
            "text": text,
            "sentiment": "negative",
            "raw_sentiment": "negative",
            "reasons": reasons
        }

    # neutral: пробуем доуточнить через причины
    reasons = predict_reasons(text)

    if len(reasons) > 0:
        final_sentiment = "negative"
        final_reasons = reasons
    else:
        final_sentiment = "neutral"
        final_reasons = []

    return {
        "text": text,
        "sentiment": final_sentiment,
        "raw_sentiment": raw_sentiment,
        "reasons": final_reasons
    }


if __name__ == "__main__":
    test_texts = [
        "Очень классный товар, всем советую",
        "Ну такое, пользоваться можно",
        "Провод сломался через два дня, качество ужасное, не советую",
        "Коробка приехала мятая, доставка долгая, товар грязный",
        "Цена завышена, ожидал намного лучшего качества",
        "Неудобно пользоваться, разъем плохо держится",
    ]

    for text in test_texts:
        result = analyze_review(text)
        print(result)
        print("-" * 60)