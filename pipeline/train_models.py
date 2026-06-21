from __future__ import annotations

# Standard Library Imports
import os
import sys

# ML/Data Imports
import joblib
import numpy as np
import pandas as pd

# Sparse Matrix Tools
# Function = to combine sparse feature matrices efficiently
from scipy.sparse import hstack, vstack

# ML Models
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier

# NLP Feature Extraction
# Function = to convert text into numerical vectors
from sklearn.feature_extraction.text import TfidfVectorizer

# Evaluation Metrics
# Function = used to evaluate model performance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dataset Splitting
# Split dataset into training and testing set
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Custom Fraud Features
from features import extract_fraud_indicators

def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset Path
def _dataset_path() -> str:
    return os.path.join(_repo_root(), "models", "fake_job_postings.csv")

# Artifacts Directory
# Function = return directory where trained models are saved
def _artifacts_dir() -> str:
    return os.path.join(_repo_root(), "models")

# Main training pipeline
def main() -> None:
    try:
        df = pd.read_csv(_dataset_path(), encoding="utf-8")     # Load dataset
    except UnicodeDecodeError:
        df = pd.read_csv(_dataset_path(), encoding="latin-1")   # Fallback encoding
    df.fillna("", inplace=True)                                 # Replace missing values with empty strings

    # Create text input which combines job title + job description
    text = (df.get("title", "") + " " + df.get("description", "")).astype(str)

    # Target Labels
    # 0 = legitimate / 1 = fraudulent
    y = df["fraudulent"].astype(int).to_numpy()

    # Train/Test Split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        text, y, test_size=0.2, random_state=42, stratify=y
    )

    # Create Vectorizer
    tfidf = TfidfVectorizer(stop_words="english", max_features=30000, ngram_range=(1, 2))
    # Fit training data
    X_train_tfidf = tfidf.fit_transform(X_train_text.tolist())
    # Transform test data
    X_test_tfidf = tfidf.transform(X_test_text.tolist())

    # Training Indicators
    X_train_ind = vstack([extract_fraud_indicators(t)[0] for t in X_train_text.tolist()])
    X_test_ind = vstack([extract_fraud_indicators(t)[0] for t in X_test_text.tolist()])

    # Combine TF-IDF + Frad Features
    X_train = hstack([X_train_tfidf, X_train_ind]).tocsr()
    X_test = hstack([X_test_tfidf, X_test_ind]).tocsr()

    # Define classifiers
    classifiers = {
        "LR": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",        # Handle class imbalance
            solver="liblinear",
            n_jobs=None,
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=300,
            random_state=42,
            early_stopping=True,
        ),
        "PA": PassiveAggressiveClassifier(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "GB": GradientBoostingClassifier(
            n_estimators=100,
            max_depth=4,
            random_state=42,
        ),
    }

    # Save TF-IDF Vectorizer
    os.makedirs(_artifacts_dir(), exist_ok=True)
    joblib.dump(tfidf, os.path.join(_artifacts_dir(), "tfidf.joblib"))
    print("Saved tfidf.joblib")

    # Training Loop
    for key, clf in classifiers.items():
        print(f"\nTraining {key}...")

        clf.fit(X_train, y_train)               # Train model
        y_pred = clf.predict(X_test)            # Predict fraud/legitimate
        acc = accuracy_score(y_test, y_pred)    # Accuracy
        print(f"  Accuracy: {acc:.4f}")
        print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraudulent"]))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

        filename = "classifier.joblib" if key == "LR" else f"{key}.joblib"
        joblib.dump(clf, os.path.join(_artifacts_dir(), filename))          # Save models
        print(f"  Saved {filename}")

    print("\n✅ All classifiers trained and saved.")


if __name__ == "__main__":
    main()
