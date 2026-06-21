import pandas as pd
from preprocessing import load_data, clean_data, select_features, encode_features, split_data

# Load data
df = pd.read_csv(r"C:\Users\USER\Documents\fake_job_detection\data\fake_job_postings.csv")

# Clean
df = clean_data(df)

# Select features
X, y = select_features(df)

# Encode
X_final, tfidf, encoder = encode_features(X)

# Split
X_train, X_test, y_train, y_test = split_data(X_final, y)

# Xtrain.shape = rows (samples), columns (features)
# Total sample = train + test
# Using 80:20 split
# 5069 features means the dataset is very high-dimensional
print("✅ Preprocessing Complete")
print("Train Shape:", X_train.shape)    # Used to train the model
print("Test Shape:", X_test.shape)      # Used to evaluate the model