import joblib

model = joblib.load("ml/model.pkl")

def predict_sentiment(text: str):
    probs = model.predict_proba([text])[0]
    print(probs)
    
    prediction = model.predict([text])[0]
    return "positive" if prediction == 1 else "negative"