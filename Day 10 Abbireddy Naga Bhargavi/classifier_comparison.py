
import pandas as pd
import time
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load the same dataset and use the same test split
data = pd.read_csv("ticket_dataset.csv")

X_train, X_test, y_train, y_test = train_test_split(
    data["ticket"],
    data["category"],
    test_size=0.4,
    random_state=42,
    stratify=data["category"]
)

# ML baseline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

# Local zero-shot-style simulation
def zero_shot_classifier(ticket):
    text = ticket.lower()

    if any(word in text for word in ["charged", "payment", "bill", "deducted", "invoice", "refund"]):
        return "Billing"
    elif any(word in text for word in ["error", "crash", "upload", "slow", "software", "application"]):
        return "Technical Support"
    elif any(word in text for word in ["login", "log in", "password", "locked", "access", "profile"]):
        return "Account Access"
    else:
        return "General Inquiry"

# Local few-shot-style simulation using example-based keyword rules
def few_shot_classifier(ticket):
    text = ticket.lower()

    examples = {
        "Billing": ["charged", "payment", "bill", "deducted", "invoice", "refund"],
        "Technical Support": ["error", "crash", "upload", "slow", "software", "application"],
        "Account Access": ["login", "log in", "password", "locked", "access", "profile"],
        "General Inquiry": ["services", "office", "timings", "company", "contact"]
    }

    scores = {
        category: sum(word in text for word in keywords)
        for category, keywords in examples.items()
    }

    return max(scores, key=scores.get)

def evaluate(name, predictions):
    print("\n" + name)
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Precision:", round(precision_score(y_test, predictions, average="macro", zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, predictions, average="macro", zero_division=0), 4))
    print("F1-score:", round(f1_score(y_test, predictions, average="macro", zero_division=0), 4))

# Measure local prediction latency for each method
def measure_predictions(function, tickets):
    times = []
    predictions = []

    for ticket in tickets:
        start = time.perf_counter()
        predictions.append(function(ticket))
        times.append(time.perf_counter() - start)

    return predictions, times

test_tickets = X_test.tolist()

zero_predictions, zero_times = measure_predictions(zero_shot_classifier, test_tickets)
few_predictions, few_times = measure_predictions(few_shot_classifier, test_tickets)

ml_start = time.perf_counter()
ml_predictions = model.predict(X_test)

ml_ticket_times = []

for ticket in test_tickets:
    start = time.perf_counter()
    model.predict([ticket])
    ml_ticket_times.append(time.perf_counter() - start)

ml_latency = time.perf_counter() - ml_start

print("TICKET CLASSIFIER COMPARISON")
print("Test samples:", len(y_test))

evaluate("ML Baseline - TF-IDF + Logistic Regression", ml_predictions)
evaluate("Zero-shot-style Local Simulation", zero_predictions)
evaluate("Few-shot-style Local Simulation", few_predictions)

print("\nLATENCY COMPARISON")
print("ML prediction time for full test set:", round(ml_latency, 6), "seconds")
print("Zero-shot total latency:", round(sum(zero_times), 6), "seconds")
print("Zero-shot p95 latency:", round(np.percentile(zero_times, 95), 6), "seconds")
print("Few-shot total latency:", round(sum(few_times), 6), "seconds")
print("Few-shot p95 latency:", round(np.percentile(few_times, 95), 6), "seconds")
print("ML p95 latency:", round(np.percentile(ml_ticket_times, 95), 6), "seconds")

print("\nAPI COST")
print("Zero-shot API cost: Not applicable (no API call)")
print("Few-shot API cost: Not applicable (no API call)")

print("\nComparison completed successfully!")
print("Note: Zero-shot and few-shot are local rule-based simulations, not actual LLM outputs.")
