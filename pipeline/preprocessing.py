import pandas as pd
import numpy as np
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack

def load_data():
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(BASE_DIR, "data", "fake_job_postings.csv")
    df = pd.read_csv(file_path)
    return df

def clean_data(df):
    # Fill missing values
    df.fillna('', inplace=True)

    # Combine important text fields
    # Reason1 = fraud patterns exist across multiple fields
    # Reason2 = combining text fields improves model accuracy
    df['text'] = (
        df['title'] + ' ' +
        df['company_profile'] + ' ' +
        df['description'] + ' ' +
        df['requirements'] + ' ' +
        df['benefits']
    )

    return df

def select_features(df):
    selected_features = [
        'text',
        'telecommuting',
        'has_company_logo',
        'has_questions',
        'employment_type',
        'required_experience',
        'required_education',
        'function'
    ]

    X = df[selected_features]
    y = df['fraudulent']

    return X, y

def encode_features(X):
    # Split features
    text_data = X['text']

    categorical_cols = [
        'employment_type',
        'required_experience',
        'required_education',
        'function'
    ]

    binary_cols = [
        'telecommuting',
        'has_company_logo',
        'has_questions'
    ]

    categorical_data = X[categorical_cols]
    binary_data = X[binary_cols]

    # TF-IDF for text
    # Purpose = convert texts > number using word importance and frequency weighting
    # This command is critical for NLP models
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)

    text_vector = tfidf.fit_transform(text_data)

    # One-hot encoding
    encoder = OneHotEncoder(handle_unknown='ignore')
    categorical_vector = encoder.fit_transform(categorical_data)

    # Convert binary to array
    binary_vector = np.array(binary_data)

    # Combine all features
    X_final = hstack([text_vector, categorical_vector, binary_vector])

    # Result = final machine learning input
    return X_final, tfidf, encoder

# Train-Test Split to prevent overfitting
def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)