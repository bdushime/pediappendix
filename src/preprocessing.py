"""Preprocessing in two parts.

1. Preprocessor   - steps done ONCE on the raw file before splitting:
                    build the target, drop the unlabeled child, drop leakage and near-empty columns.
2. ClinicalCleaner - rule-based cleaning of the FEATURES (impossible values -> missing,
                    text -> numbers, missing-diameter flag). It learns nothing from data, and it is
                    the first step of the saved Pipeline, so the API applies exactly the same rules.

Median filling and scaling are NOT here: they learn from data, so they live inside the
sklearn Pipeline (see models.py) and are refit on every training fold.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "surgery_needed"

# Known only AFTER the treatment decision (or an ID) -> using them would be cheating.
LEAKAGE_COLUMNS = ["Management", "Severity", "Diagnosis", "Length_of_Stay",
                   "Diagnosis_Presumptive", "US_Number"]

# The 34 raw columns the model uses (what is left after dropping leakage columns and the
# 18 columns that are more than 50% empty). These are also the fields of the API form.
NUMERIC_FEATURES = ["Age", "BMI", "Height", "Weight", "Alvarado_Score",
                    "Paedriatic_Appendicitis_Score", "Appendix_Diameter", "Body_Temperature",
                    "WBC_Count", "Neutrophil_Percentage", "RBC_Count", "Hemoglobin", "RDW",
                    "Thrombocyte_Count", "CRP"]
YES_NO_FEATURES = ["Appendix_on_US", "Migratory_Pain", "Lower_Right_Abd_Pain",
                   "Contralateral_Rebound_Tenderness", "Coughing_Pain", "Nausea",
                   "Loss_of_Appetite", "Neutrophilia", "Dysuria", "Psoas_Sign",
                   "Ipsilateral_Rebound_Tenderness", "US_Performed", "Free_Fluids"]
URINE_FEATURES = ["Ketones_in_Urine", "RBC_in_Urine", "WBC_in_Urine"]
OTHER_FEATURES = ["Sex", "Peritonitis", "Stool"]
RAW_FEATURES = NUMERIC_FEATURES + YES_NO_FEATURES + URINE_FEATURES + OTHER_FEATURES

# The 36 numeric columns that come out of ClinicalCleaner (same order every time).
MODEL_FEATURES = (["Age", "BMI", "Sex", "Height", "Weight", "Alvarado_Score",
                   "Paedriatic_Appendicitis_Score", "Appendix_on_US", "Appendix_Diameter",
                   "Migratory_Pain", "Lower_Right_Abd_Pain", "Contralateral_Rebound_Tenderness",
                   "Coughing_Pain", "Nausea", "Loss_of_Appetite", "Body_Temperature", "WBC_Count",
                   "Neutrophil_Percentage", "Neutrophilia", "RBC_Count", "Hemoglobin", "RDW",
                   "Thrombocyte_Count", "Ketones_in_Urine", "RBC_in_Urine", "WBC_in_Urine", "CRP",
                   "Dysuria", "Peritonitis", "Psoas_Sign", "Ipsilateral_Rebound_Tenderness",
                   "US_Performed", "Free_Fluids", "Stool_constipation", "Stool_diarrhea",
                   "Appendix_Diameter_missing"])

YES_NO_MAP = {"yes": 1, "no": 0}
SEX_MAP = {"male": 1, "female": 0}
URINE_MAP = {"no": 0, "+": 1, "++": 2, "+++": 3}            # has a natural order
PERITONITIS_MAP = {"no": 0, "local": 1, "generalized": 2}  # has a natural order


class Preprocessor:
    """Turns the raw table into X (raw features) and y (target)."""

    def __init__(self, features=None):
        self._features = list(features or RAW_FEATURES)

    @property
    def features(self):
        return list(self._features)  # a copy, so nobody changes the list by accident

    @staticmethod
    def build_target(df):
        """Drop children with no label; surgery_needed = 1 for every surgical management."""
        labeled = df[df["Management"].notna()].copy()
        labeled[TARGET] = (labeled["Management"] != "conservative").astype(int)
        return labeled

    def split_features_target(self, df):
        labeled = self.build_target(df)
        labeled = labeled.drop(columns=[c for c in LEAKAGE_COLUMNS if c in labeled.columns])
        return labeled[self._features].copy(), labeled[TARGET].copy()


class ClinicalCleaner(BaseEstimator, TransformerMixin):
    """sklearn step: raw columns (text + numbers) -> 36 numeric columns, with NaN kept for the imputer."""

    def fit(self, X, y=None):
        return self  # nothing to learn: every rule is fixed in advance

    def transform(self, X):
        df = pd.DataFrame(X).copy()
        for col in RAW_FEATURES:            # a column absent from the input = all missing
            if col not in df.columns:
                df[col] = np.nan

        for col in NUMERIC_FEATURES:        # "abc" or None -> NaN
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Impossible values -> missing (the imputer will fill them later)
        df.loc[df["Body_Temperature"] < 30, "Body_Temperature"] = np.nan
        df.loc[df["BMI"] < 10, "BMI"] = np.nan
        df.loc[(df["Age"] < 1) & (df["Height"] > 100), "Age"] = np.nan
        df.loc[df["RBC_Count"] > 8, "RBC_Count"] = np.nan
        df.loc[df["Hemoglobin"] > 25, "Hemoglobin"] = np.nan
        df.loc[df["RDW"] > 30, "RDW"] = np.nan

        # Text -> numbers (an unknown text value becomes NaN)
        for col in YES_NO_FEATURES:
            df[col] = df[col].map(YES_NO_MAP)
        df["Sex"] = df["Sex"].map(SEX_MAP)
        for col in URINE_FEATURES:
            df[col] = df[col].map(URINE_MAP)
        df["Peritonitis"] = df["Peritonitis"].map(PERITONITIS_MAP)

        # Stool has no order -> two yes/no columns
        stool = df["Stool"]
        df["Stool_constipation"] = stool.map({"normal": 0, "diarrhea": 0, "constipation": 1,
                                              "constipation, diarrhea": 1})
        df["Stool_diarrhea"] = stool.map({"normal": 0, "constipation": 0, "diarrhea": 1,
                                          "constipation, diarrhea": 1})

        # Appendix not seen on ultrasound is itself information
        df["Appendix_Diameter_missing"] = df["Appendix_Diameter"].isna().astype(int)

        return df[MODEL_FEATURES].astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array(MODEL_FEATURES)
