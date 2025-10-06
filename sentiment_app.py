# sentiment_app.py

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv")
data = data[['tweet','label']]  # Assuming 0=negative, 1=positive
X = data['tweet']
y = data['label']

# Split and vectorize
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
tfidf = TfidfVectorizer(stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# Streamlit app
st.title("Sentiment Analysis App")
user_input = st.text_area("Enter a tweet/review:")
if st.button("Predict"):
    vec_input = tfidf.transform([user_input])
    prediction = model.predict(vec_input)
    sentiment = "Positive 😊" if prediction[0]==1 else "Negative 😞"
    st.write("Sentiment:", sentiment)
