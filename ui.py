import streamlit as st
import pickle
import re

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text

st.title("Spam Email Classifier")

email = st.text_area("Enter email text:")

if st.button("Predict"):
    cleaned = clean_text(email)
    vector = vectorizer.transform([cleaned])
    result = model.predict(vector)[0]

    if result == 1:
        st.error("🚨 Spam Email")
    else:
        st.success("✅ Not Spam")
