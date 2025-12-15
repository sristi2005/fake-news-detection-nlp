import streamlit as st
import pandas as pd
import re
import string
import nltk
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# --- Download Stopwords ---
nltk.download('stopwords')
from nltk.corpus import stopwords

# --- Streamlit App Title ---
st.title("📰 Fake News Detection using NLP")
st.write("This app classifies news articles as **Real** or **Fake** using Natural Language Processing (NLP).")

# --- Text Cleaning Function ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text


# --- Load Dataset ---
@st.cache_data
def load_data():
    fake = pd.read_csv("./data/fake.csv/fake.csv")
    real = pd.read_csv("./data/true.csv/true.csv")

    fake["label"] = "FAKE"
    real["label"] = "REAL"

    df = pd.concat([fake, real]).reset_index(drop=True)
    df = df.sample(frac=1, random_state=42)  # shuffle
    return df

data = load_data()
st.write("✅ Dataset loaded successfully:", data.shape)


# --- Train Model ---
@st.cache_resource
def train_model():
    x = data['text']
    y = data['label']
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=7
    )

    tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    tfidf_train = tfidf_vectorizer.fit_transform(x_train)
    tfidf_test = tfidf_vectorizer.transform(x_test)

    pac = PassiveAggressiveClassifier(max_iter=50)
    pac.fit(tfidf_train, y_train)
    y_pred = pac.predict(tfidf_test)

    # --- Metrics ---
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    return pac, tfidf_vectorizer, acc, cm, report

model, vectorizer, accuracy, cm, report = train_model()
st.success(f"✅ Model trained successfully with **{round(accuracy*100, 2)}% accuracy!**")


# --- Model Performance Metrics ---
st.subheader("📊 Model Performance Metrics")
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df.style.highlight_max(axis=0))


# --- Confusion Matrix ---
st.subheader("🧮 Confusion Matrix")
fig, ax = plt.subplots()
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['FAKE', 'REAL'],
    yticklabels=['FAKE', 'REAL'],
    ax=ax
)
ax.set_xlabel('Predicted Label')
ax.set_ylabel('Actual Label')
st.pyplot(fig)


# --- Bar Graph for Metrics ---
st.subheader("📈 Precision, Recall, F1-score Visualization")
metrics_to_plot = report_df.loc[['FAKE', 'REAL'], ['precision', 'recall', 'f1-score']]
st.bar_chart(metrics_to_plot)


# --- User Input Section ---
st.subheader("🧠 Try It Yourself!")
user_input = st.text_area("Paste a news article or headline below 👇:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        cleaned_text = clean_text(user_input)
        input_vec = vectorizer.transform([cleaned_text])
        prediction = model.predict(input_vec)[0]

        if prediction.lower() == "fake":
            st.error("🚨 This news seems **FAKE**!")
        else:
            st.success("✅ This news seems **REAL**!")
