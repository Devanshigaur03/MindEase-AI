import pandas as pd

# Machine Learning Libraries

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

import joblib

# Load Dataset

data = pd.read_csv(
    'datasets/emotion_dataset.csv',
    on_bad_lines='skip'
)
# Remove Empty Rows

data.dropna(inplace=True)

# Show Dataset

print(data.columns)

# Remove Empty Rows

data.dropna(inplace=True)

# Input and Output

X = data['Subtitle']
y = data['Emotion']

# Convert Text into Numbers

vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model

model = LogisticRegression()

model.fit(X_train, y_train)

# Predictions

y_pred = model.predict(X_test)

# Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Save Model

joblib.dump(model, 'emotion_model.pkl')

# Save Vectorizer

joblib.dump(vectorizer, 'vectorizer.pkl')

print("AI Model Trained Successfully")