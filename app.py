import pandas as pd
import re
import numpy as np

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("dataset.csv")

X = data["email"].fillna("")
y = data["label"]

# Feature extraction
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

# Text vectorization
vectorizer = TfidfVectorizer()
text_features = vectorizer.fit_transform(X)

# Additional features
extra_features = csr_matrix(
    np.array([extract_features(email) for email in X])
)

# Combine features
X_features = hstack([text_features, extra_features])

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_features, y)

# Application
print("\n====================================")
print("       PHISHING EMAIL DETECTOR")
print("====================================")

while True:

    email = input("\nEnter email content (or type exit): ")

    if email.lower() == "exit":
        print("Thank you for using our application!")
        break

    # Extract features
    text_input = vectorizer.transform([email])

    extra_input = csr_matrix(
        np.array([extract_features(email)])
    )

    final_input = hstack([text_input, extra_input])

    # Predict
    prediction = model.predict(final_input)[0]

    print("\n====================================")

    if prediction == "Phishing":
        print("WARNING: PHISHING EMAIL DETECTED!")
    else:
        print("EMAIL CLASSIFICATION: SAFE")

    print("====================================")