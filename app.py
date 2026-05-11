import streamlit as st
from transformers import pipeline

# تحميل الموديل
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

sentiment_pipeline = load_model()

# واجهة Streamlit
st.title("Sentiment Analysis Tool 🧠")

user_input = st.text_input("Enter your sentence here:")

if user_input:
    result = sentiment_pipeline(user_input)
    label = result[0]['label']
    score = result[0]['score']

    if label == "POSITIVE":
        st.success(f"Result: {label} (Confidence: {score:.2f})")
    else:
        st.error(f"Result: {label} (Confidence: {score:.2f})")