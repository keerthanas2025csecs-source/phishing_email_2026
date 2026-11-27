import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import numpy as np

from scipy.sparse import hstack, csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
data = pd.read_csv("dataset.csv")

X = data["email"].fillna("")
y = data["label"]

# Extract URL-related features
def extract_features(email):
    urls = re.findall(r'https?://\S+|www\.\S+', email.lower())

    suspicious_words = [
        "verify", "urgent", "password", "blocked",
        "suspended", "claim", "winner", "login"
    ]

    return [
        len(urls),
        sum(word in email.lower() for word in suspicious_words),
        int("@" in email),
        int(bool(re.search(r'http://', email.lower())))
    ]

# Convert email text into numerical features
vectorizer = TfidfVectorizer()
text_features = vectorizer.fit_transform(X)

# Extract additional features
url_features = csr_matrix(np.array([
    extract_features(email) for email in X
]))

# Combine both feature sets
X_features = hstack([text_features, url_features])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_features, y, test_size=0.2,
    random_state=42, stratify=y
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Model Accuracy:", accuracy_score(y_test, y_pred) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=["Safe", "Phishing"])

sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Safe", "Phishing"],
    yticklabels=["Safe", "Phishing"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Phishing Email Detection")
plt.savefig("confusion_matrix.png")
plt.show()