
import pandas as pd
import time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Load the sample ticket dataset
data = pd.read_csv("ticket_dataset.csv")

X = data["ticket"]
y = data["category"]

# Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

# Create the TF-IDF and Logistic Regression model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train and measure model execution time
start_time = time.perf_counter()
model.fit(X_train, y_train)
training_time = time.perf_counter() - start_time

# Predict test tickets
start_time = time.perf_counter()
predictions = model.predict(X_test)
latency = time.perf_counter() - start_time

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions, average="macro", zero_division=0)
recall = recall_score(y_test, predictions, average="macro", zero_division=0)
f1 = f1_score(y_test, predictions, average="macro", zero_division=0)

print("ML BASELINE: TF-IDF + LOGISTIC REGRESSION")
print("\nDataset size:", len(data))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nEvaluation Metrics")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1-score:", round(f1, 4))

print("\nTraining Time:", round(training_time, 6), "seconds")
print("Prediction Latency:", round(latency, 6), "seconds")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("ML baseline evaluation completed successfully!")
