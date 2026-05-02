# Sentiment Analysis API (FastAPI + scikit-learn)

Учебный проект, демонстрирующий полный ML-пайплайн:

- подготовка данных
- обучение модели
- оценка качества
- сохранение модели (`model.pkl`)
- интеграция в API (FastAPI)
- инференс через HTTP

Цель — понять, как модель становится частью backend-сервиса.

---

# Возможности

POST `/predict`

```json
{
  "text": "Отель был ужасный"
}
```

Ответ:

```json
{
  "sentiment": "negative"
}
```

---

# Модель и признаки

Используется Pipeline:

```
text → preprocessing → TF-IDF → LogisticRegression → prediction
```

## Преобразование текста

- приведение к нижнему регистру
- нормализация символов (ё → е)
- удаление пунктуации
- нормализация пробелов

Важно: преобразование должно быть частью Pipeline (через `preprocessor`), чтобы одинаково применяться на train и inference.

## TF-IDF (признаки)

`TfidfVectorizer` переводит текст в числовое представление:

- токенизация (разбиение на слова)
- расчёт важности слов (TF-IDF)
- формирование разреженного вектора

Параметры:

- `ngram_range=(1, 2)` — учитываются слова и биграммы
- `analyzer="char_wb"` — анализ текста на уровне символов (char n-grams), а не слов  
- `min_df` / `max_df` — фильтрация редких и слишком частых токенов (опционально)

### Что делает `analyzer="char_wb"`

Вместо слов модель разбивает текст на части слов (символьные n-граммы).
Пример: "идеальный" → "иде", "деа", "еал", "аль", "льн", ...

Почему это важно:

- модель начинает учитывать формы слов  
  (`идеально`, `идеальный`, `идеальная`)
- лучше работает с русским языком  
- меньше зависит от точного совпадения слов  

Важно:

`char_wb` (word boundaries) учитывает границы слов,  
то есть n-граммы не "склеиваются" между словами.

## Logistic Regression (модель)

Линейный классификатор, оценивающий вероятность класса:

- вход: вектор признаков
- выход: вероятность `P(y=1|x)`
- решение по порогу (по умолчанию 0.5)

Полезные параметры:

- `class_weight="balanced"` — балансировка классов
- `C` — сила регуляризации
- `max_iter` — число итераций

---

# Обучение

```bash
python ml/train_model.py
```

Основные шаги:

1. Разделение на train/test
2. Добавление `core_train_data` в обучающую выборку
3. Обучение Pipeline
4. Оценка метрик
5. Сохранение модели

```python
pipeline.fit(X_train, y_train)
```

`fit()` обучает:

- словарь и веса TF-IDF
- коэффициенты модели

Результат — обученный pipeline.

---

# Предсказание

```python
predictions = pipeline.predict(X_test)
proba = pipeline.predict_proba(X_test)
```

Pipeline применяет те же шаги, что и при обучении.

---

# Оценка качества

```python
from sklearn.metrics import classification_report, confusion_matrix

print(classification_report(y_test, predictions))
print(confusion_matrix(y_test, predictions))
```

## Метрики

- Precision — доля корректных предсказаний класса среди всех предсказаний этого класса
- Recall — доля найденных объектов класса среди всех реальных объектов
- F1-score — гармоническое среднее precision и recall
- Support — количество объектов класса
- Accuracy — доля правильных ответов

## Интерпретация

- высокий precision → модель редко ошибается, когда предсказывает класс
- высокий recall → модель редко пропускает класс
- F1-score → баланс между ними

## Confusion Matrix

Показывает, где именно модель ошибается:

- True Positive (TP)
- False Positive (FP)
- False Negative (FN)
- True Negative (TN)

---

# Улучшение качества модели

## 1. Кросс-валидация

```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(pipeline, texts, labels, cv=5)
print(scores.mean())
```

Позволяет получить более стабильную оценку качества.

## 2. Подбор гиперпараметров

```python
from sklearn.model_selection import GridSearchCV

params = {
  "vectorizer__ngram_range": [(1,1), (1,2)],
  "model__C": [0.1, 1, 10]
}

search = GridSearchCV(pipeline, params, cv=3)
search.fit(X_train, y_train)
```

## 3. Баланс классов

```python
LogisticRegression(class_weight="balanced")
```

Актуально при перекосе данных.

## 4. Работа с порогом

По умолчанию используется 0.5:

```python
proba = pipeline.predict_proba(X_test)
```

Можно менять порог, если важнее recall или precision.

## 5. Ошибки на данных

Анализировать конкретные тексты:

- где модель ошиблась
- какие слова влияют

---

# Ограничения текущего решения

- маленький dataset
- нет лемматизации
- чувствительность к формулировкам
- нет контекстного понимания

---

# Возможные улучшения

- увеличить dataset
- добавить лемматизацию (pymorphy2, natasha)
- использовать другие модели (Naive Bayes, SVM)
- перейти на embeddings (BERT)
- логировать предсказания
- хранить данные и метрики

---

# Запуск API

```bash
uvicorn app.main:app --reload
```

Документация:

```
http://127.0.0.1:8000/docs
```

---

# Зависимости

```bash
pip install -r requirements.txt
```

Основные:

- fastapi
- uvicorn
- scikit-learn
- joblib

---

# Пример запроса

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"Отличный сервис\"}"
```

---

# Вывод

Качество модели определяется не только алгоритмом, но и:

- качеством данных
- признаками
- корректной оценкой

Практический вывод: основная работа в ML — это итерации над данными и признаками, а не только выбор модели.

