import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from dataset import data
from preprocessing import preprocess_texts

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

# --- 3. Oчистка текста ---
X_train = preprocess_texts(X_train)
X_test = preprocess_texts(X_test)

# --- 4. Pipeline - цепочка шагов обработки данных ---
pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(ngram_range=(1, 2))),
    ("model", LogisticRegression()) 
])

# --- 5. Обучение ---
pipeline.fit(X_train, y_train)

# --- 6. Предсказания ---
predictions = pipeline.predict(X_test)

# --- 7. Оценка ---
print(classification_report(y_test, predictions, zero_division=0))
print(confusion_matrix(y_test, predictions))

# --- 8. Сохранение ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

joblib.dump(pipeline, MODEL_PATH)