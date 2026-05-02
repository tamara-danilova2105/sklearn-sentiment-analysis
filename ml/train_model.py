import joblib
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from dataset import regular_data, core_train_data
from preprocessing import preprocess_texts

# --- 1. Разделяем dataset ---
# JS: data.map(([text]) => text)
regular_texts = [text for text, label in regular_data]

# JS: data.map(([_, label]) => label === "positive" ? 1 : 0)
regular_labels = [1 if label == "positive" else 0 for _, label in regular_data]

# --- 2. Делим на train/test ---
X_train, X_test, y_train, y_test = train_test_split(
    regular_texts,
    regular_labels,
    test_size=0.2,
    random_state=42,
    stratify=regular_labels
)

core_texts = [text for text, _ in core_train_data]
core_labels = [1 if label == "positive" else 0 for _, label in core_train_data]

X_train = X_train + core_texts
y_train = y_train + core_labels

# --- 3. Oчистка текста ---
X_train = preprocess_texts(X_train)
X_test = preprocess_texts(X_test)

# --- 4. Pipeline - цепочка шагов обработки данных ---
pipeline = Pipeline([
    ("vectorizer", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
    ("model", LogisticRegression()) 
])

# --- 5. Обучение ---
pipeline.fit(X_train, y_train)

# --- 6. Предсказания ---
predictions = pipeline.predict(X_test)

# --- 7. Оценка ---
print("Accuracy:", accuracy_score(y_test, predictions)) #общая доля правильных ответов
print(classification_report(y_test, predictions, zero_division=0))
print(confusion_matrix(y_test, predictions))

for text, true, pred in zip(X_test, y_test, predictions):
    if true != pred:
        print(f"TEXT: {text}")
        print(f"TRUE: {true}, PRED: {pred}")
        print("------")

# --- 8. Сохранение ---
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

joblib.dump(pipeline, MODEL_PATH)