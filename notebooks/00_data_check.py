"""
00_data_check.py - reproduces every fact in docs/proposal_facts.md.
Run from the Final_project folder:   python notebooks/00_data_check.py
"""
import pandas as pd

df = pd.read_csv("data/raw/pediatric_appendicitis.csv")

# 1. Size and types
print("Shape (rows, columns):", df.shape)
print("Column types:", df.dtypes.astype(str).value_counts().to_dict())

# 2. Target: surgery (1) vs conservative (0)
print("\nManagement values:", df["Management"].value_counts(dropna=False).to_dict())
df = df[df["Management"].notna()].copy()
df["surgery"] = (df["Management"] != "conservative").astype(int)
print("Surgery counts:", df["surgery"].value_counts().to_dict())
print("Surgery share:", round(df["surgery"].mean(), 2))

# 3. Missing values
missing = df.isna().mean().sort_values(ascending=False)
print("\nColumns with any missing:", (missing > 0).sum(), "of", df.shape[1])
print("Complete rows (no missing at all):", len(df.dropna()))
print("Most-missing columns:\n", missing.head(8).round(2))

# 4. Suspicious values
print("\nRanges:")
print(df[["Age", "BMI", "Body_Temperature", "WBC_Count", "CRP"]].describe().loc[["min", "max"]])
print("Body temperature below 35 C:", (df["Body_Temperature"] < 35).sum())

# 5. Messy categories
print("\nDistinct values in Lymph_Nodes_Location:", df["Lymph_Nodes_Location"].nunique())
print("Distinct values in Diagnosis_Presumptive:", df["Diagnosis_Presumptive"].nunique())
