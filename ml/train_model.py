import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from dataset import data

# --- 1. Разделяем dataset ---
# JS: data.map(([text]) => text)
texts = [text for text, label in data]

# JS: data.map(([_, label]) => label === "positive" ? 1 : 0)
labels = [1 if label == "positive" else 0 for _, label in data]

# --- 2. Делим на train/test ---
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    labels,
    test_size=0.2,   # 20% на тест
    random_state=42  # фиксируем случайность
)

print("TRAIN:")
for item in X_train:
    print(item)

print("\nTEST:")
for item in X_test:
    print(item)

# --- 3. Pipeline - цепочка шагов обработки данных ---
pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(ngram_range=(1, 2))),
    ("model", LogisticRegression()) 
])

# --- 4. Обучение ---
pipeline.fit(X_train, y_train)

# --- 5. Предсказания ---
predictions = pipeline.predict(X_test)

# --- 6. Оценка ---
print(classification_report(y_test, predictions))

# --- 7. Сохранение ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

joblib.dump(pipeline, MODEL_PATH)