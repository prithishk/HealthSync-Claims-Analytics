# notebooks/eda.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------
# 1. File Paths
# ---------------------------------------------------------------------
BASE_DIR = "/Users/admin/Desktop/GIT/Prithish/HealthSync_Claims_Analytics"
INPUT_PATH = os.path.join(BASE_DIR, "data", "processed", "claims_cleaned.parquet")

# ---------------------------------------------------------------------
# 2. Load Data
# ---------------------------------------------------------------------
print("📂 Loading cleaned claims dataset...")
df = pd.read_parquet(INPUT_PATH)
print(f"✅ Loaded dataframe with shape: {df.shape}")
print("\n🔍 Columns:\n", df.columns.tolist())

# ---------------------------------------------------------------------
# 3. Basic Overview
# ---------------------------------------------------------------------
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Summary Statistics ---")
print(df.describe(include='all').T)

# ---------------------------------------------------------------------
# 4. Missing Values
# ---------------------------------------------------------------------
missing = df.isnull().sum().sort_values(ascending=False)
missing = missing[missing > 0]
print("\n--- Missing Values ---")
print(missing)

if not missing.empty:
    plt.figure(figsize=(10, 5))
    sns.barplot(x=missing.index, y=missing.values)
    plt.xticks(rotation=45, ha='right')
    plt.title("Missing Values per Column")
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------
# 5. Numeric Distribution
# ---------------------------------------------------------------------
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols].hist(bins=30, figsize=(15, 10))
plt.suptitle("Numeric Feature Distributions", fontsize=14)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# 6. Correlation Heatmap
# ---------------------------------------------------------------------
plt.figure(figsize=(10, 8))
sns.heatmap(df[num_cols].corr(), cmap='coolwarm', annot=False)
plt.title("Correlation Heatmap of Numeric Features")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------
# 7. Top Categories (for a few categorical variables)
# ---------------------------------------------------------------------
cat_cols = df.select_dtypes(exclude=np.number).columns

for col in cat_cols[:5]:  # Show top 5 categorical features
    plt.figure(figsize=(8, 4))
    df[col].value_counts().head(10).plot(kind='bar')
    plt.title(f"Top Categories in '{col}'")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------
# 8. Outlier Detection (Boxplots)
# ---------------------------------------------------------------------
for col in num_cols[:5]:  # Show first 5 numeric columns
    plt.figure(figsize=(6, 3))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------------------
# 9. Summary Insights
# ---------------------------------------------------------------------
print("\n✅ EDA Completed Successfully!")
print(f"Numeric columns: {len(num_cols)}, Categorical columns: {len(cat_cols)}")
print("Visuals displayed for distributions, correlations, and top categories.")
