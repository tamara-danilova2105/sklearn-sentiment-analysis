import re


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.replace("ё", "е")

    # Оставляем русские/английские буквы, цифры и пробелы
    text = re.sub(r"[^а-яa-z0-9\s]", " ", text)

    # Убираем лишние пробелы
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_texts(texts: list[str]) -> list[str]:
    return [preprocess_text(text) for text in texts]