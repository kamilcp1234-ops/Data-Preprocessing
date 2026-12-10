import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("dataset/titanic.csv")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Handle missing values

# Replace missing Age values with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Replace missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column
df = df.drop(columns=["Cabin"])

# Check missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDataset Shape After Cleaning:")
print(df.shape)

# Categorical Encoding

# Binary encoding for Sex
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# One-hot encoding for Embarked
df = pd.get_dummies(df, columns=["Embarked"], dtype=int)

# Remove unnecessary columns
df = df.drop(columns=["PassengerId", "Name", "Ticket"])

# Display encoded dataset
print("\nDataset After Encoding:")
print(df.head())

print("\nData Types After Encoding:")
print(df.dtypes)

print("\nDataset Shape After Encoding:")
print(df.shape)

# Outlier Detection using Boxplots

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df["Age"])
plt.title("Age Before Outlier Removal")

plt.subplot(1, 2, 2)
sns.boxplot(y=df["Fare"])
plt.title("Fare Before Outlier Removal")

plt.tight_layout()
plt.savefig("results/boxplot_before.png")
plt.show()
# Remove outliers using IQR

before_rows = len(df)

for column in ["Age", "Fare"]:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df = df[
        (df[column] >= lower_limit) &
        (df[column] <= upper_limit)
    ]

print("\nRows Before Outlier Removal:", before_rows)
print("Rows After Outlier Removal:", len(df))
print("Total Rows Removed:", before_rows - len(df))

# Boxplots After Outlier Removal

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(y=df["Age"], color="green")
plt.title("Age After Outlier Removal")

plt.subplot(1, 2, 2)
sns.boxplot(y=df["Fare"], color="green")
plt.title("Fare After Outlier Removal")

plt.tight_layout()
plt.savefig("results/boxplot_after.png")
plt.show()

# Feature Scaling

from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Numerical columns to scale
numerical_columns = ["Age", "Fare"]

# Normalization
normalizer = MinMaxScaler()

df_normalized = df.copy()

df_normalized[numerical_columns] = normalizer.fit_transform(
    df[numerical_columns]
)

# Standardization
standardizer = StandardScaler()

df_standardized = df.copy()

df_standardized[numerical_columns] = standardizer.fit_transform(
    df[numerical_columns]
)

# Display results
print("\nOriginal Values:")
print(df[numerical_columns].head())

print("\nNormalized Values:")
print(df_normalized[numerical_columns].head())

print("\nStandardized Values:")
print(df_standardized[numerical_columns].head())

# Save processed datasets

df.to_csv("dataset/cleaned_titanic.csv", index=False)

df_normalized.to_csv("dataset/normalized_titanic.csv", index=False)

df_standardized.to_csv("dataset/standardized_titanic.csv", index=False)

# Final dataset verification
print("\nFinal Dataset Shape:", df.shape)
print("Total Missing Values:", df.isnull().sum().sum())

print("\nAll datasets saved successfully!")