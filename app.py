from fastapi import FastAPI
import pickle
import re

app = FastAPI()

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text

@app.post("/predict")
def predict(email: str):
    email = clean_text(email)
    vector = vectorizer.transform([email])
    result = model.predict(vector)[0]

    return {"prediction": "Spam" if result == 1 else "Not Spam"}