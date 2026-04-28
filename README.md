# Sentiment Analysis API (FastAPI + scikit-learn)

Небольшой учебный проект, в котором реализован end-to-end пайплайн анализа тональности текста:

- обучение модели на scikit-learn
- сохранение модели (model.pkl)
- API на FastAPI
- предсказание (inference) через HTTP

Проект сделан для практики и понимания, как ML интегрируется в backend.

---

# Возможности

API принимает текст и возвращает его тональность:

POST /predict

{
  "text": "Отель был ужасный"
}

Ответ:

{
  "sentiment": "negative"
}

---

# Архитектура проекта

ml/
  ├── dataset.py
  ├── train_model.py
  └── model.pkl

app/
  ├── api/
  ├── services/
  ├── schemas/
  └── main.py

---

# Как работает модель

Pipeline = цепочка шагов обработки данных:

text → TF-IDF → LogisticRegression → prediction
текст → vectorizer → числа → model → prediction

Используется:

- TfidfVectorizer(ngram_range=(1, 2))
- LogisticRegression

1. TfidfVectorizer
До модели текст надо превратить в числа.
Пример:
```
hotel is amazing
```

→ превращается в вектор:

```
[0.1, 0.0, 0.3, 0.7, ...]
```

`TfidfVectorizer`:

- разбивает текст на слова (tokenization)
- считает важность слов (TF-IDF)
- строит числовой вектор

ngram_range=(1, 2)
модель видит фразы ("ужасный отель", "не работал кондиционер"), а не только отдельные слова.

2. LogisticRegression — это модель для классификации
она отвечает на вопрос: этот текст positive или negative?

Как она работает по сути:

- получает числа (features) на вход
- считает вероятность принадлежности к классу
- возвращает класс

если > 0.5 → positive, иначе → negative

Это сигмоида (logistic function), берёт любое число (−∞ … +∞) и превращает его в вероятность (0 … 1)


---

# Обучение модели

python ml/train_model.py

Что происходит:
1. Разделение данных на train/test
2. Обучение модели
3. Вывод метрик (classification_report)
4. Сохранение model.pkl

pipeline.fit(X_train, y_train)
Очень важный момент: fit НЕ возвращает ответы

Он:

- обучает параметры модели (w, b)
- настраивает vectorizer (словарь слов)

То есть после получаешь обученную систему:
text → vectorizer → model → prediction

результат — это сама обученная модель

---

# Предсказания Predicition

predictions = pipeline.predict(X_test)

Вот здесь уже:

- берутся новые тексты (X_test)
- проходят через pipeline
- модель возвращает классы

---

# Оценка Quality Metrics

from sklearn.metrics import classification_report
print(classification_report(y_test, predictions))

## Основные метрики для классификации

1. Accuracy - сколько угадали / всего
2. Precision - из предсказанных positive — сколько реально positive
3. Recall - из всех реальных positive — сколько нашли
4. F1-score - баланс precision и recall


# Запуск API

uvicorn app.main:app --reload

Документация:

http://127.0.0.1:8000/docs

---

# Зависимости

pip install -r requirements.txt

Основные:
- fastapi
- uvicorn
- scikit-learn
- joblib

---

# Пример запроса

curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"text\": \"Отличный сервис\"}"

---

# Наблюдения из практики

## 1. Модель не понимает язык
Она не читает текст, а считает статистику:
слова → веса → результат

## 2. Dataset важнее кода
Ошибки чаще связаны с данными, а не с кодом

## 3. Контекст критичен
"жарко" ≠ всегда негатив  
"жарко в номере" → уже жалоба

## 4. Переобучение на словах
Модель может переоценить слово (например "жарко" → всегда negative)

## 5. ML — это не правила
Это вероятностная модель, а не if-условия

---

# Что можно улучшить

- увеличить dataset
- добавить лемматизацию
- попробовать другие модели (Naive Bayes, SVM)
- использовать embeddings (BERT)
- логирование предсказаний
- хранение данных в БД

---

# Цель проекта

Понять:

как ML становится частью backend-сервиса

---

# Вывод

80% ML — это данные, а не модель
