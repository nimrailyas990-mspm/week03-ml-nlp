"""Section 1 — Machine Learning: text classification with scikit-learn.

Run:  python src/text_classification.py
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "support_messages.csv"


def sentiment_demo():
    """Small dataset + CountVectorizer + Naive Bayes (Phase 01 example)."""
    texts = [
        "I love this course",
        "This course is excellent",
        "I hate this course",
        "This course is terrible",
    ]
    labels = ["positive", "positive", "negative", "negative"]

    vectorizer = CountVectorizer()
    features = vectorizer.fit_transform(texts)  # text -> word-count vectors

    model = MultinomialNB()
    model.fit(features, labels)  # TRAINING: learn from labelled examples

    new_text = ["I really love this course"]
    prediction = model.predict(vectorizer.transform(new_text))  # INFERENCE
    print("=== Sentiment demo (CountVectorizer + Naive Bayes) ===")
    print(f"Vocabulary: {sorted(vectorizer.vocabulary_)}")
    print(f"New text: {new_text[0]!r} -> Prediction: {prediction[0]}")
    print()


def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path)
    return df["message"], df["label"]


def train_classifier(path=DATA_PATH):
    """Support-ticket classifier: TF-IDF + Logistic Regression with a train/test split."""
    texts, labels = load_dataset(path)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(X_train, y_train)  # TRAINING
    predictions = pipeline.predict(X_test)  # evaluate on unseen data

    print("=== Support-ticket classifier (TF-IDF + Logistic Regression) ===")
    print(f"Training examples: {len(X_train)}   Test examples: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    return pipeline


def predict_new(pipeline):
    """INFERENCE: use the trained model on brand-new text."""
    new_messages = [
        "I cannot remember my password",
        "The portal shows a server error",
        "My fee voucher is not updated",
        "What is the last date for admission?",
    ]
    print("=== Predictions for new messages ===")
    for message, label in zip(new_messages, pipeline.predict(new_messages)):
        print(f"{label:<10} <- {message}")
    print()


def main():
    sentiment_demo()
    pipeline = train_classifier()
    predict_new(pipeline)


if __name__ == "__main__":
    main()
