import streamlit as st
import numpy as np
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import csv
import sys
csv.field_size_limit(sys.maxsize)

# Download stopwords automatically
nltk.download('stopwords')

# Load dataset
news_df = pd.read_csv('train.csv',nrows=5000,engine='python',encoding='latin1', on_bad_lines='skip')

# Fill missing values
news_df = news_df.fillna(' ')

# Create content column
# news_df['content'] = news_df['title']
news_df['content'] = news_df['title'] + " " + news_df['text']

# Initialize stemmer
ps = PorterStemmer()

# Store stopwords once (faster)
stop_words = set(stopwords.words('english'))

# Text preprocessing function
def stemming(content):
    stemmed_content = re.sub('[^a-zA-Z]', ' ', content)
    stemmed_content = stemmed_content.lower()
    stemmed_content = stemmed_content.split()
    
    stemmed_content = [
        ps.stem(word) for word in stemmed_content 
        if word not in stop_words
    ]

    return " ".join(stemmed_content)

# Apply stemming
news_df['content'] = news_df['content'].apply(stemming)

# Features and labels
X = news_df['content'].values
y = news_df['label'].values

# Vectorization
vector = TfidfVectorizer()
vector.fit(X)
X = vector.transform(X)

# Train test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=2
)

# Train model
# model = LogisticRegression()
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB() 
model.fit(X_train, Y_train)

# ---------------- STREAMLIT UI ----------------

st.title("📰 Fake News Detector")

input_text = st.text_area("Enter News Article")

def prediction(input_text):
    stemmed_input = stemming(input_text)
    input_data = vector.transform([stemmed_input])
    pred = model.predict(input_data)
    return pred[0]

if st.button("Check News"):
    pred = prediction(input_text)

    if pred == 1:
        st.error("⚠️ The News is Fake")
    else:
        st.success("✅ The News is Real")