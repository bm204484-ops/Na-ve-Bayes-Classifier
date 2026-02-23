import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="IMDB Sentiment", layout="centered")
st.title("IMDB Sentiment Analysis")

file = st.file_uploader("Upload IMDB CSV", type="csv")

if file:
    df = pd.read_csv(file)
    
    if "review" in df.columns and "sentiment" in df.columns:
        df["sentiment"] = df["sentiment"].map({"positive": 1, "negative": 0})
        
        X_train, X_test, y_train, y_test = train_test_split(
            df["review"], df["sentiment"], test_size=0.2, random_state=42
        )
        
        tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
        X_train_tfidf = tfidf.fit_transform(X_train)
        X_test_tfidf = tfidf.transform(X_test)
        
        model = MultinomialNB()
        model.fit(X_train_tfidf, y_train)
        pred = model.predict(X_test_tfidf)
        
        acc = accuracy_score(y_test, pred)
        st.success(f"Model Training Complete! Accuracy: {acc:.4f}")

        st.divider()
        st.subheader("Test the Model")
        user_review = st.text_area("Enter a movie review to analyze:")
        
        if st.button("Analyze Sentiment"):
            if user_review.strip():
                vec = tfidf.transform([user_review])
                prediction = model.predict(vec)[0]
                label = "Positive" if prediction == 1 else "Negative"
                
                if label == "Positive":
                    st.write(f"Result: **{label}** 😊")
                else:
                    st.write(f"Result: **{label}** 😞")
            else:
                st.warning("Please enter some text.")
    else:
        st.error("CSV must contain 'review' and 'sentiment' columns.")
