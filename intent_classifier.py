import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load intent dataset
data = pd.read_csv("intent_data.csv")

# Separate text and labels
X = data["text"]
y = data["intent"]

# Convert text to numerical features
vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Train classifier
model = LogisticRegression()
model.fit(X_vectorized, y)

# Save trained model and vectorizer
pickle.dump(model, open("intent_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Intent classifier trained and saved successfully.")
