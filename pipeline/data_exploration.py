import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(r"C:\Users\USER\Documents\IndeedChecker1\data\fake_job_postings.csv")

# Plot bar
df['fraudulent'].value_counts().plot(kind='bar')

# 1. Basic Info
print("🔹 Dataset Shape:", df.shape)            # (job posts, features)
print("\n🔹 Columns:\n", df.columns.tolist())

# 2. Data Types
print("\n🔹 Data Types:\n", df.dtypes)

# 3. Preview
print("\n🔹 First 5 Rows:\n", df.head())

# 4. Missing Values
# The text fields are messy which it must be cleaned
# Impact: affect preprocessing
print("\n🔹 Missing Values:\n", df.isnull().sum())

# 5. Fraud Distribution
# The dataset are heavily imbalanced
# The model will always predict "real" and the accuracy becomes misleading
print("\n🔹 Fraudulent Distribution:\n", df['fraudulent'].value_counts()) 

# 6. Percentage of Fraud
fraud_percent = df['fraudulent'].value_counts(normalize=True) * 100
print("\n🔹 Fraud Percentage:\n", fraud_percent)

# 7. Unique Values (Categorical Insight)
# Need to be encoded into numbers
categorical_cols = [
    'employment_type',
    'required_experience',
    'required_education',
    'function'
]

for col in categorical_cols:
    print(f"\n🔹 Unique values in {col}:")
    print(df[col].unique())

plt.title("Fraud vs Real Jobs")
plt.xticks([0, 1], ['Real', 'Fraud'])
plt.show()