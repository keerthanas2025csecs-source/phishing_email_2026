import streamlit as st
import pandas as pd
import re
import numpy as np

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Page configuration
st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="centered"
)

# Load dataset
@st.cache_resource
def train_model():
    data = pd.read_csv("dataset.csv")

    X = data["email"].fillna("")
    y = data["label"]

    def extract_features(email):
        email = email.lower()

        urls = re.findall(r'https?://\S+|www\.\S+', email)

        suspicious_words = [
            "verify", "urgent", "password", "blocked",
            "suspended", "claim", "winner", "login"
        ]

        return [
            len(urls),
            sum(word in email for word in suspicious_words),
            int("@" in email),
            int("http://" in email)
        ]

    vectorizer = TfidfVectorizer()
    text_features = vectorizer.fit_transform(X)

    extra_features = csr_matrix(
        np.array([extract_features(email) for email in X])
    )

    X_features = hstack([text_features, extra_features])

    model = LogisticRegression(max_iter=1000)
    model.fit(X_features, y)

    return model, vectorizer, extract_features


model, vectorizer, extract_features = train_model()

# Dashboard
st.title("🛡️ Phishing Email Detection")
st.write("Machine Learning Based Email Security System")

st.divider()

st.subheader("Analyze Your Email")

email = st.text_area(
    "Paste your email content here:",
    height=180,
    placeholder="Enter email content..."
)

if st.button("Check Email", use_container_width=True):

    if email.strip() == "":
        st.warning("Please enter an email first.")

    else:
        text_input = vectorizer.transform([email])

        extra_input = csr_matrix(
            np.array([extract_features(email)])
        )

        final_input = hstack([text_input, extra_input])

        prediction = model.predict(final_input)[0]

        st.divider()

        if prediction == "Phishing":
            st.error("⚠️ PHISHING EMAIL DETECTED!")
            st.write("This email contains suspicious characteristics.")

        else:
            st.success("✅ EMAIL CLASSIFIED AS SAFE")
            st.write("No strong phishing indicators were detected.")

st.divider()

st.caption("Phishing Email Detection System | Python + Scikit-learn")
st.caption("Educational prototype. Predictions are not guaranteed.")