import re


def clean_text(text: str) -> str:
    """Простейшая очистка текста для baseline-версии."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


if __name__ == "__main__":
    sample = "Очень понравились!!! Супер товар :) https://example.com"
    print(clean_text(sample))