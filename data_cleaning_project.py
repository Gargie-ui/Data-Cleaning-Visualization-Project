# ============================================
# DATA CLEANING & VISUALIZATION PROJECT
# ============================================

# STEP 1: IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Optional settings
plt.rcParams["figure.figsize"] = (10, 5)
sns.set_style("whitegrid")

# ============================================
# STEP 2: LOAD DATASET
# ============================================

# Replace with your dataset file
df = pd.read_csv("netflix_titles.csv")

# Display first 5 rows
print("First 5 Rows:")
print(df.head())

# ============================================
# STEP 3: UNDERSTAND THE DATA
# ============================================

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================
# STEP 4: HANDLE MISSING VALUES
# ============================================

# Fill numeric missing values with mean
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

# Fill categorical missing values with mode
categorical_cols = df.select_dtypes(include='object').columns

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ============================================
# STEP 5: REMOVE DUPLICATES
# ============================================

print("\nDuplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates removed!")

# ============================================
# STEP 6: HANDLE OUTLIERS
# ============================================

# Using IQR Method
for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("\nOutliers removed!")

# ============================================
# STEP 7: DATA VISUALIZATION
# ============================================

# ----- Histogram -----
plt.figure()
df[numeric_cols[0]].hist(bins=30)
plt.title("Distribution Plot")
plt.xlabel(numeric_cols[0])
plt.ylabel("Frequency")
plt.show()

# ----- Correlation Heatmap -----
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")
plt.show()

# ----- Boxplot -----
plt.figure()
sns.boxplot(x=df[numeric_cols[0]])
plt.title("Boxplot")
plt.show()

# ----- Count Plot (Categorical Data) -----
if len(categorical_cols) > 0:
    plt.figure()
    sns.countplot(x=df[categorical_cols[0]])
    plt.title("Category Counts")
    plt.xticks(rotation=45)
    plt.show()

# ============================================
# STEP 8: SAVE CLEANED DATA
# ============================================

df.to_csv("cleaned_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")

# ============================================
# STEP 9: FINAL INSIGHTS
# ============================================

print("\nProject Completed Successfully!")
print("Final Shape of Dataset:", df.shape)