import streamlit as st
import pickle
import re
import nltk
import os

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "models", "category_model.pkl")

priority_path = os.path.join(BASE_DIR, "models", "priority_model.pkl")

vectorizer_path = os.path.join(BASE_DIR, "models", "vectorizer.pkl")


with open(model_path, 'rb') as f:
    category_model = pickle.load(f)

with open(priority_path, 'rb') as f:
    priority_model = pickle.load(f)

with open(vectorizer_path, 'rb') as f:
    vectorizer = pickle.load(f)

stop_words = set(stopwords.words('english'))

lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

st.sidebar.title("About Project")

st.sidebar.info(
    """
    This project uses Machine Learning and NLP
    to automatically classify support tickets.
    """
)

st.title("🎫 AI Support Ticket Classifier")

st.markdown(
    """
    This AI system classifies customer support tickets into:
    
    - Ticket Category
    - Priority Level
    
    Built using:
    - NLP
    - TF-IDF
    - Logistic Regression
    - Streamlit
    """
)


st.subheader("Example Tickets")

st.code("Payment deducted but refund not received")

st.code("Unable to login into my account")

st.code("Need information about premium plans")

st.write("Enter a customer support ticket below:")

user_input = st.text_area("Ticket Description")

if st.button("Predict"):

    cleaned = clean_text(user_input)

    vectorized = vectorizer.transform([cleaned])

    category_prediction = category_model.predict(vectorized)

    priority_prediction = priority_model.predict(vectorized)

    st.subheader("Prediction Results")

    st.success(f"Category: {category_prediction[0]}")

    st.warning(f"Priority: {priority_prediction[0]}")